"""Prove that distributed training computes the same thing as single-process training.

For each strategy we train the same model on the same *global* batches

    * once in one process (the whole batch in one micro-batch), and
    * once with ``world`` processes, each owning 1/world of every batch and accumulating it in
      ``accum`` micro-batches (gradients all-reduced once per step, ``no_sync`` before that),

using SGD so the update is linear in the gradient, then compare every parameter. A bug in
gradient synchronisation, loss scaling, gradient accumulation or sharding shows up as a
difference far above float32 round-off.

    python dgpt_dist/verify_equivalence.py --world 2 --accum 2            # CPU / Gloo
    python dgpt_dist/verify_equivalence.py --world 2 --backend nccl       # needs >= 2 GPUs
    python dgpt_dist/verify_equivalence.py --strategy fsdp --world 2

Exit status is non-zero on failure; ``--json`` writes the numbers for benchmarks/results/.
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import sys
import tempfile

import torch
import torch.distributed as dist

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path[:0] = [os.path.join(ROOT, "src"), ROOT]

from engine import train_step  # noqa: E402
from model import GPT, GPTConfig  # noqa: E402
from parallel import DistCtx, fsdp_full_state_dict, spawn_workers, worker_scope, wrap_ddp, wrap_fsdp  # noqa: E402

CFG = dict(vocab_size=64, block_size=16, n_layer=2, n_head=2, n_embd=32, dropout=0.0)
GLOBAL_BATCH, STEPS, LR = 8, 4, 0.05


def _data(steps: int):
    g = torch.Generator().manual_seed(123)
    x = torch.randint(0, CFG["vocab_size"], (steps, GLOBAL_BATCH, CFG["block_size"]), generator=g)
    y = torch.randint(0, CFG["vocab_size"], (steps, GLOBAL_BATCH, CFG["block_size"]), generator=g)
    return x, y


def _fresh_model(device: str) -> GPT:
    torch.manual_seed(0)
    return GPT(GPTConfig(**CFG)).to(device)


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def run_reference(device: str = "cpu") -> dict:
    model = _fresh_model(device)
    opt = torch.optim.SGD(model.parameters(), lr=LR)
    x, y = _data(STEPS)
    for s in range(STEPS):
        train_step(model, opt, [(x[s], y[s])], grad_clip=1.0, device=device)
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def _worker(rank, world, port, accum, strategy, backend, out_path, done_dir):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port), RANK=str(rank), WORLD_SIZE=str(world))
    with worker_scope(rank, world, done_dir):
        cuda = backend == "nccl"
        if cuda:
            torch.cuda.set_device(rank)
        dist.init_process_group(backend, rank=rank, world_size=world)
        device = f"cuda:{rank}" if cuda else "cpu"
        ctx = DistCtx(rank, rank, world, device, strategy)
        raw = _fresh_model(device)
        model = wrap_ddp(raw, ctx) if strategy == "ddp" else wrap_fsdp(raw, ctx, bf16=False)
        opt = torch.optim.SGD(model.parameters(), lr=LR)
        x, y = _data(STEPS)
        per_rank = GLOBAL_BATCH // world
        for s in range(STEPS):
            xs = x[s, rank * per_rank : (rank + 1) * per_rank].split(per_rank // accum)
            ys = y[s, rank * per_rank : (rank + 1) * per_rank].split(per_rank // accum)
            train_step(model, opt, list(zip(xs, ys)), grad_clip=1.0, device=device)
        state = fsdp_full_state_dict(model) if strategy == "fsdp" else raw.state_dict()
        if rank == 0:
            torch.save({k: v.detach().cpu() for k, v in state.items()}, out_path)


def check_equivalence(world: int = 2, accum: int = 1, strategy: str = "ddp", backend: str = "gloo") -> dict:
    assert GLOBAL_BATCH % (world * accum) == 0
    ref = run_reference("cuda:0" if backend == "nccl" else "cpu")
    with tempfile.TemporaryDirectory() as tmp:
        out = os.path.join(tmp, "dist.pt")
        teardown_note = spawn_workers(_worker, (world, _free_port(), accum, strategy, backend, out), nprocs=world)
        got = torch.load(out, weights_only=True)
    keys = set(ref) & set(got)
    assert keys, "no parameters to compare (state-dict key mismatch)"
    max_diff = max((ref[k].float() - got[k].float()).abs().max().item() for k in keys)
    result = {
        "strategy": strategy, "world": world, "accum": accum, "backend": backend,
        "steps": STEPS, "global_batch": GLOBAL_BATCH, "params_compared": len(keys),
        "max_abs_param_diff": max_diff, "tolerance": 1e-5, "passed": max_diff < 1e-5,
    }
    if teardown_note:  # the comparison above is complete; the abort happened after it was computed
        result["teardown_abort"] = teardown_note
    return result


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--world", type=int, default=2)
    p.add_argument("--accum", type=int, default=1)
    p.add_argument("--strategy", choices=["ddp", "fsdp"], default="ddp")
    p.add_argument("--backend", choices=["gloo", "nccl"], default="gloo")
    p.add_argument("--json", default=None, help="write the result here")
    a = p.parse_args()
    result = check_equivalence(a.world, a.accum, a.strategy, a.backend)
    print(json.dumps(result, indent=2))
    if a.json:
        with open(a.json, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2)
    sys.exit(0 if result["passed"] else 1)


if __name__ == "__main__":
    main()
