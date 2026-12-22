"""Process-group setup and the DDP / FSDP wrappers used by ``train.train``.

Everything is launched the same way: ``torchrun`` (or SLURM + torchrun) sets RANK,
LOCAL_RANK, WORLD_SIZE and MASTER_*; the backend is NCCL when CUDA is present and Gloo on
CPU, which is how the multi-process logic is verified without a GPU.
"""

from __future__ import annotations

import functools
import os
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

    On a clean exit every rank first waits for the others: destroying the group while a peer is
    still finishing its last collective can abort that peer ("terminate called without an
    active exception"), which CI hit once on a 2-vCPU Linux runner (the same commit passed in
    another run). After an error there is no barrier - a crashed peer would never arrive.
    """
    if ctx.world > 1 and dist.is_initialized():
        if clean:
            dist.barrier()
        dist.destroy_process_group()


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
