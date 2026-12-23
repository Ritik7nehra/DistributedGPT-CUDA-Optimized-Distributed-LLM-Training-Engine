"""FSDP (FULL_SHARD) training with per-block wrapping and optional activation checkpointing.

    torchrun --standalone --nproc_per_node=2 dgpt_dist/fsdp_train.py \
        --data data/input.txt --config configs/distributed.yaml --activation-checkpointing

Same loop as every other strategy (``train.train(strategy="fsdp")``). Checkpoints gather the
full weights on rank 0; optimizer state is not saved for FSDP, so ``--resume`` restores weights
only. Without CUDA it runs on CPU with Gloo, which verifies numerics but not memory savings.
"""

from __future__ import annotations

import argparse
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path[:0] = [os.path.join(ROOT, "src"), ROOT]

from parallel import enable_activation_checkpointing  # noqa: E402,F401  (re-exported for tests)
from parallel import finish_worker  # noqa: E402
from train import add_common_args, config_from_args, train  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="FSDP training")
    add_common_args(parser)
    parser.add_argument("--activation-checkpointing", action="store_true")
    parser.set_defaults(config="configs/distributed.yaml", out_dir="checkpoints_fsdp")
    args = parser.parse_args()
    train(config_from_args(args), args.data, args.out_dir, args.device, args.seed, args.resume,
          peak_tflops=args.peak_tflops, strategy="fsdp",
          activation_checkpointing=args.activation_checkpointing)
    finish_worker()  # results are saved; skip interpreter teardown (see parallel.finish_worker)


if __name__ == "__main__":
    main()
