"""Multi-GPU (or multi-process CPU/Gloo) training with PyTorch DDP.

    torchrun --standalone --nproc_per_node=2 dgpt_dist/ddp_train.py \
        --data data/input.txt --config configs/distributed.yaml

This is a thin launcher: the loop is ``train.train(strategy="ddp")``, i.e. the same code path
(gradient accumulation with ``no_sync``, bf16 autocast, fixed validation set, exact summary)
as single-process training.
"""

from __future__ import annotations

import argparse
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path[:0] = [os.path.join(ROOT, "src"), ROOT]

from parallel import finish_worker  # noqa: E402
from train import add_common_args, config_from_args, train  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="DDP training")
    add_common_args(parser)
    parser.set_defaults(config="configs/distributed.yaml", out_dir="checkpoints_ddp")
    args = parser.parse_args()
    train(config_from_args(args), args.data, args.out_dir, args.device, args.seed, args.resume,
          peak_tflops=args.peak_tflops, strategy="ddp")
    finish_worker()  # results are saved; skip interpreter teardown (see parallel.finish_worker)


if __name__ == "__main__":
    main()
