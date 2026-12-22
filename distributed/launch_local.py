"""Run DDP / FSDP training as ``--nproc`` local processes without ``torchrun``.

Useful on macOS (where torchrun's c10d rendezvous can hang), in CI and in tests. It sets the
same environment variables torchrun would (RANK, WORLD_SIZE, MASTER_ADDR/PORT) and calls
``train.train`` in every process; with CUDA it uses NCCL, otherwise Gloo.

    python distributed/launch_local.py --nproc 2 --strategy ddp --data data/input.txt \
        --config configs/tiny.yaml --max-steps 200
"""

from __future__ import annotations

import argparse
import os
import socket
import sys

import torch.multiprocessing as mp

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path[:0] = [os.path.join(ROOT, "src"), ROOT]

from train import add_common_args, config_from_args, train  # noqa: E402


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _worker(rank, world, port, kwargs):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port), RANK=str(rank),
                      LOCAL_RANK=str(rank), WORLD_SIZE=str(world))
    train(**kwargs)


def spawn_train(world: int, **train_kwargs) -> None:
    """Launch ``train(**train_kwargs)`` in ``world`` processes and wait for them."""
    mp.spawn(_worker, args=(world, _free_port(), train_kwargs), nprocs=world, join=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Local multi-process launcher")
    add_common_args(parser)
    parser.add_argument("--nproc", type=int, default=2)
    parser.add_argument("--strategy", choices=["ddp", "fsdp"], default="ddp")
    parser.add_argument("--activation-checkpointing", action="store_true")
    args = parser.parse_args()
    spawn_train(
        args.nproc,
        cfg=config_from_args(args), data_path=args.data, out_dir=args.out_dir, device=args.device,
        seed=args.seed, resume=args.resume, peak_tflops=args.peak_tflops, strategy=args.strategy,
        activation_checkpointing=args.activation_checkpointing,
    )


if __name__ == "__main__":
    main()
