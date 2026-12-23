"""Measurements that feed (and check) the performance model.

* ``run_comm_bench``  - time all-reduce / all-gather / reduce-scatter over a range of message sizes
* ``run_step_bench``  - time real DDP / FSDP2 / single-process training steps and count the bytes of
                        weights, gradients and optimizer state each rank really holds

Both run on whatever is available: NCCL with one process per GPU when at least ``world`` GPUs
exist, otherwise Gloo on CPU. Workers are spawned through ``parallel.spawn_workers``.
"""

from __future__ import annotations

import json
import os
import socket
import statistics
import tempfile
import time

import torch

from envinfo import sync
from model import GPT, GPTConfig
from parallel import spawn_workers, worker_scope

OPS = ("all_reduce", "all_gather", "reduce_scatter")


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def pick_backend(world: int) -> tuple[str, str]:
    """(backend, device kind) for ``world`` processes on this machine."""
    if torch.cuda.is_available() and torch.cuda.device_count() >= world:
        return "nccl", "cuda"
    return "gloo", "cpu"


def _init(rank: int, world: int, port: int, backend: str, threads: int | None):
    import torch.distributed as dist

    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port), RANK=str(rank), WORLD_SIZE=str(world))
    if backend == "nccl":
        torch.cuda.set_device(rank)
    elif threads:
        torch.set_num_threads(threads)
    dist.init_process_group(backend, rank=rank, world_size=world)
    return f"cuda:{rank}" if backend == "nccl" else "cpu"


def _comm_worker(rank, world, port, backend, sizes, reps, threads, out_path, done_dir):
    import torch.distributed as dist

    with worker_scope(rank, world, done_dir):
        device = _init(rank, world, port, backend, threads)
        result = {op: {"bytes": [], "median_s": [], "min_s": []} for op in OPS}
        for nbytes in sizes:
            n = max(world, (nbytes // 4) // world * world)  # float32 elements, divisible by the world size
            full = torch.ones(n, device=device)
            part = torch.ones(n // world, device=device)
            gathered = torch.empty(n, device=device)
            scattered = torch.empty(n // world, device=device)
            calls = {
                "all_reduce": lambda: dist.all_reduce(full),
                "all_gather": lambda: dist.all_gather_into_tensor(gathered, part),  # n bytes gathered in total
                "reduce_scatter": lambda: dist.reduce_scatter_tensor(scattered, full),  # n bytes reduced in total
            }
            for op, call in calls.items():
                for _ in range(3):
                    call()
                times = []
                for _ in range(reps):
                    dist.barrier()
                    sync(device)
                    t = time.perf_counter()
                    call()
                    sync(device)
                    times.append(time.perf_counter() - t)
                    full.fill_(1.0)  # all-reduce grows the values; keep them finite
                result[op]["bytes"].append(n * 4)
                result[op]["median_s"].append(statistics.median(times))
                result[op]["min_s"].append(min(times))
        if rank == 0:
            with open(out_path, "w", encoding="utf-8") as f:
                json.dump(result, f)


def run_comm_bench(world: int, sizes: list[int], reps: int = 15, threads: int | None = None) -> dict:
    backend, kind = pick_backend(world)
    with tempfile.TemporaryDirectory() as tmp:
        out = os.path.join(tmp, "comm.json")
        spawn_workers(_comm_worker, (world, free_port(), backend, sizes, reps, threads, out), nprocs=world)
        with open(out, encoding="utf-8") as f:
            data = json.load(f)
    return {"world": world, "backend": backend, "device_kind": kind, "reps": reps, "ops": data}


# ----------------------------------------------------------------------------- real training steps
def tensor_bytes(t) -> int:
    """Bytes this rank holds for ``t`` (the local shard if it is a DTensor); 0-d scalars are ignored."""
    if t is None:
        return 0
    if hasattr(t, "to_local"):
        t = t.to_local()
    return 0 if t.dim() == 0 else t.numel() * t.element_size()


def state_bytes(model, optimizer) -> dict:
    """Bytes of weights, gradients and optimizer state held by this rank (after at least one step)."""
    params = list(model.parameters())
    opt = sum(tensor_bytes(v) for st in optimizer.state.values() for v in st.values() if torch.is_tensor(v))
    return {"params": sum(tensor_bytes(p) for p in params), "grads": sum(tensor_bytes(p.grad) for p in params),
            "optimizer": opt}


def _step_worker(rank, world, port, backend, strategy, size_cfg, batch, steps, threads, out_path, done_dir):
    import torch.distributed as dist

    from engine import train_step
    from parallel import DistCtx, wrap_ddp, wrap_fsdp

    with worker_scope(rank, world, done_dir):
        device = _init(rank, world, port, backend, threads)
        cfg = GPTConfig(vocab_size=96, dropout=0.0, **size_cfg)
        torch.manual_seed(0)
        raw = GPT(cfg).to(device)
        ctx = DistCtx(rank, rank, world, device, strategy)
        if strategy == "independent":  # same processes, same barriers, but no gradient communication at all
            model = raw
        else:
            model = wrap_ddp(raw, ctx) if strategy == "ddp" else wrap_fsdp(raw, ctx, bf16=False)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
        g = torch.Generator().manual_seed(rank)
        x = torch.randint(0, 96, (batch, cfg.block_size), generator=g).to(device)
        cuda = device.startswith("cuda")
        if cuda:
            torch.cuda.reset_peak_memory_stats()
        for _ in range(3):
            train_step(model, opt, [(x, x)], 1.0, device)
        times = []
        for _ in range(steps):
            dist.barrier()
            sync(device)
            t = time.perf_counter()
            train_step(model, opt, [(x, x)], 1.0, device)
            sync(device)
            times.append(time.perf_counter() - t)
        mine = {"rank": rank, "state": state_bytes(model, opt),
                "peak_bytes": torch.cuda.max_memory_allocated() if cuda else None, "step_s": times}
        gathered = [None] * world
        dist.all_gather_object(gathered, mine)
        if rank == 0:
            with open(out_path, "w", encoding="utf-8") as f:
                json.dump(gathered, f)


def _single_step_bench(size_cfg, batch, steps, threads, device) -> dict:
    from engine import train_step

    if device == "cpu" and threads:
        torch.set_num_threads(threads)
    cfg = GPTConfig(vocab_size=96, dropout=0.0, **size_cfg)
    torch.manual_seed(0)
    model = GPT(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    g = torch.Generator().manual_seed(0)
    x = torch.randint(0, 96, (batch, cfg.block_size), generator=g).to(device)
    cuda = device.startswith("cuda")
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    for _ in range(3):
        train_step(model, opt, [(x, x)], 1.0, device)
    times = []
    for _ in range(steps):
        sync(device)
        t = time.perf_counter()
        train_step(model, opt, [(x, x)], 1.0, device)
        sync(device)
        times.append(time.perf_counter() - t)
    return {"rank": 0, "state": state_bytes(model, opt),
            "peak_bytes": torch.cuda.max_memory_allocated() if cuda else None, "step_s": times}


def run_step_bench(strategy: str, world: int, size_cfg: dict, batch: int, steps: int = 12,
                   threads: int | None = None) -> dict:
    """Real training steps.

    ``single`` is the compute-only reference (world 1). ``independent`` runs ``world`` processes that
    each train their own copy with no gradient communication: the compute time under the same
    resource contention (shared cores, memory bandwidth), without the collectives.
    """
    backend, kind = pick_backend(world)
    if strategy == "single":
        if world != 1:
            raise ValueError("the single-process reference has world size 1")
        device = "cuda:0" if (kind == "cuda" or torch.cuda.is_available()) else "cpu"
        ranks = [_single_step_bench(size_cfg, batch, steps, threads, device)]
    else:
        with tempfile.TemporaryDirectory() as tmp:
            out = os.path.join(tmp, "steps.json")
            spawn_workers(_step_worker, (world, free_port(), backend, strategy, size_cfg, batch, steps, threads, out),
                          nprocs=world)
            with open(out, encoding="utf-8") as f:
                ranks = json.load(f)
    return {"strategy": strategy, "world": world, "backend": backend, "device_kind": kind, "batch": batch,
            "ranks": ranks, "median_step_s": statistics.median(t for r in ranks for t in r["step_s"]),
            "threads": threads}
