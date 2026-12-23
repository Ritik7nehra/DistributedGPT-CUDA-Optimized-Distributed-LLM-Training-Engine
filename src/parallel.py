"""Process-group setup and the DDP / FSDP wrappers used by ``train.train``.

Everything is launched the same way: ``torchrun`` (or SLURM + torchrun) sets RANK,
LOCAL_RANK, WORLD_SIZE and MASTER_*; the backend is NCCL when CUDA is present and Gloo on
CPU, which is how the multi-process logic is verified without a GPU.
"""

from __future__ import annotations

import functools
import gc
import multiprocessing
import os
import sys
import tempfile
import warnings
from contextlib import contextmanager
from dataclasses import dataclass

import torch
import torch.distributed as dist

from envinfo import pick_device


@dataclass
class DistCtx:
    rank: int = 0
    local_rank: int = 0
    world: int = 1
    device: str = "cpu"
    strategy: str = "single"  # single | ddp | fsdp

    @property
    def is_main(self) -> bool:
        return self.rank == 0


def init_distributed(strategy: str, device: str | None = None) -> DistCtx:
    if strategy == "single":
        return DistCtx(device=pick_device(device))
    rank = int(os.environ.get("RANK", 0))
    local = int(os.environ.get("LOCAL_RANK", 0))
    world = int(os.environ.get("WORLD_SIZE", 1))
    use_cuda = torch.cuda.is_available() and device in (None, "cuda")
    if use_cuda:
        torch.cuda.set_device(local)
    if not dist.is_initialized():
        dist.init_process_group(backend="nccl" if use_cuda else "gloo", rank=rank, world_size=world)
    return DistCtx(rank, local, world, f"cuda:{local}" if use_cuda else "cpu", strategy)


def shutdown(ctx: DistCtx, clean: bool = True) -> None:
    """Tear down the process group.

    On a clean exit every rank first waits for the others, and collectable wrappers (a DDP/FSDP
    module that is no longer referenced still holds the group) are released before it is
    destroyed. After an error there is no barrier - a crashed peer would never arrive.

    This makes teardown orderly but cannot make it safe: on 2-vCPU Linux CI runners a rank
    still died with ``terminate called without an active exception`` (a C++ thread destroyed
    while joinable) in two different tests on two Python versions, once with a barrier already
    in place. Launchers that own their worker processes therefore use ``worker_scope`` and
    ``spawn_workers`` below, which keep that crash from being mistaken for a training failure.
    """
    if ctx.world > 1 and dist.is_initialized():
        if clean:
            dist.barrier()
        gc.collect()
        dist.destroy_process_group()


# ----------------------------------------------------------------------------- spawned workers
def finish_worker(code: int = 0) -> None:
    """Leave this process now, skipping interpreter finalisation.

    The recorded CI aborts happened while c10d/Gloo C++ objects were being destroyed. A worker
    whose results are already on disk gains nothing from that teardown, so it flushes its output
    and exits directly. Only call this from a spawned worker, after its work is saved.
    """
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)


def mark_done(done_dir: str, rank: int) -> None:
    """Record that ``rank`` finished all of its work (everything it produces is on disk)."""
    with open(os.path.join(done_dir, f"done-{rank}"), "w"):
        pass


@contextmanager
def worker_scope(rank: int, world: int, done_dir: str):
    """Body of a spawned distributed worker: ``with worker_scope(rank, world, done_dir): ...``.

    On success: mark the rank done, wait for the peers, destroy the group, and exit the process
    without interpreter finalisation (``finish_worker``, only in a spawned child). On an exception: destroy the group
    best-effort without waiting for peers and re-raise, so ``mp.spawn`` reports the real error.
    """
    try:
        yield
    except BaseException:
        if dist.is_initialized():
            try:
                dist.destroy_process_group()
            except Exception:
                pass
        raise
    mark_done(done_dir, rank)
    shutdown(DistCtx(rank=rank, local_rank=rank, world=world), clean=True)
    if multiprocessing.parent_process() is not None:  # a spawned child; never hard-exit someone's own process
        finish_worker(0)


def teardown_only_abort(exc: BaseException, done_dir: str, nprocs: int) -> bool:
    """True when ``exc`` is a SIGABRT from a rank after *every* rank had finished its work."""
    return (getattr(exc, "signal_name", None) == "SIGABRT"
            and all(os.path.exists(os.path.join(done_dir, f"done-{r}")) for r in range(nprocs)))


def spawn_workers(fn, args: tuple, nprocs: int) -> str | None:
    """``mp.spawn(fn, args + (done_dir,), nprocs)`` that does not fail on a teardown-only abort.

    Workers wrap their body in ``worker_scope(rank, world, done_dir)``. If a rank is killed by
    SIGABRT *after all ranks marked themselves done*, the work the caller asked for is complete
    and saved, so this returns a note (and warns) instead of raising; the abort stays visible.
    Any other failure - an exception, a signal before the work finished, another signal - raises.
    """
    import torch.multiprocessing as mp
    from torch.multiprocessing.spawn import ProcessExitedException

    with tempfile.TemporaryDirectory() as done_dir:
        try:
            mp.spawn(fn, args=(*args, done_dir), nprocs=nprocs, join=True)
        except ProcessExitedException as exc:
            if not teardown_only_abort(exc, done_dir, nprocs):
                raise
            note = f"rank {exc.error_index} aborted during process-group teardown after all ranks finished"
            warnings.warn(note, RuntimeWarning, stacklevel=2)
            return note
    return None


def wrap_ddp(raw: torch.nn.Module, ctx: DistCtx) -> torch.nn.Module:
    from torch.nn.parallel import DistributedDataParallel as DDP

    on_cuda = ctx.device.startswith("cuda")
    return DDP(raw, device_ids=[ctx.local_rank] if on_cuda else None)


def enable_activation_checkpointing(model: torch.nn.Module) -> None:
    """Recompute each transformer Block in backward instead of storing its activations."""
    from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
        CheckpointImpl,
        apply_activation_checkpointing,
        checkpoint_wrapper,
    )

    from model import Block

    wrap = functools.partial(checkpoint_wrapper, checkpoint_impl=CheckpointImpl.NO_REENTRANT)
    apply_activation_checkpointing(model, checkpoint_wrapper_fn=wrap, check_fn=lambda m: isinstance(m, Block))


def wrap_fsdp(raw: torch.nn.Module, ctx: DistCtx, bf16: bool) -> torch.nn.Module:
    """FSDP2 (``fully_shard``): shard every transformer Block, then the root, in place.

    Parameters become DTensors sharded over the world; each Block all-gathers its weights just
    before use and reduce-scatters its gradients afterwards. ``bf16`` keeps fp32 master shards
    but computes in bf16 and reduces gradients in fp32. The model is sharded *in place*, so the
    returned module is ``raw`` itself. (Gradient accumulation reduce-scatters every micro-batch:
    a little more communication, but gradients stay sharded - no unsharded accumulation buffer.)
    """
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard

    mesh = init_device_mesh("cuda" if ctx.device.startswith("cuda") else "cpu", (ctx.world,))
    kwargs = {"mesh": mesh}
    if bf16:
        kwargs["mp_policy"] = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
    for block in raw.blocks:
        fully_shard(block, **kwargs)
    fully_shard(raw, **kwargs)
    return raw


def fsdp_full_state_dict(model: torch.nn.Module) -> dict:
    """Gather the full (unsharded) weights on CPU. Collective: every rank must call it."""
    from torch.distributed.checkpoint.state_dict import StateDictOptions, get_model_state_dict

    return get_model_state_dict(model, options=StateDictOptions(full_state_dict=True, cpu_offload=True))


class StateHolder:
    """Adapter so ``save_checkpoint`` can persist an already-gathered state dict."""

    def __init__(self, state: dict):
        self._state = state

    def state_dict(self) -> dict:
        return self._state
