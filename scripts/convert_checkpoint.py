"""Convert a pre-0.2 checkpoint to the weights-only format used for serving.

Old DDP-era checkpoints (written by the previous checkpoint_utils) also pickled optimizer and
RNG state, including NumPy arrays, which ``torch.load(weights_only=True)`` rejects. This keeps
model, config and step, and drops the rest.

    python scripts/convert_checkpoint.py old/ckpt.pt new/ckpt.pt

Only run it on files you trust: reading the old format requires a full (pickle) load.
"""

from __future__ import annotations

import argparse
import os

import torch


def convert(src: str, dst: str) -> dict:
    payload = torch.load(src, map_location="cpu", weights_only=False)  # old format: trusted files only
    for key in ("model", "config"):
        if key not in payload:
            raise ValueError(f"{src} has no '{key}' entry: not a DistributedGPT checkpoint")
    out = {"model": payload["model"], "config": dict(payload["config"]), "step": int(payload.get("step", 0))}
    os.makedirs(os.path.dirname(dst) or ".", exist_ok=True)
    tmp = dst + ".tmp"
    torch.save(out, tmp)
    os.replace(tmp, dst)
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("src")
    p.add_argument("dst")
    a = p.parse_args()
    out = convert(a.src, a.dst)
    print(f"wrote {a.dst} (step {out['step']}); copy tokenizer.json next to it before serving")


if __name__ == "__main__":
    main()
