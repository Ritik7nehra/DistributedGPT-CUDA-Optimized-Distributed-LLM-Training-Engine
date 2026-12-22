"""Multi-seed training study with n-gram baselines (benchmarks/results/study-*.json).

    python scripts/run_study.py --data data/input.txt --steps 1500 --seeds 1 2 3

Trains each variant from several seeds and reports mean +- std of the final validation loss
(nats and bits/char), next to unigram / bigram baselines computed on the same text, so a
reader can tell "the model learned something" from "the model exists".
"""

from __future__ import annotations

import argparse
import json
import math
import os
import socket
import statistics
import sys
import tempfile
import time
from collections import Counter

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path[:0] = [os.path.join(ROOT, "src"), os.path.join(ROOT, "monitoring"), ROOT]

from envinfo import collect_environment, file_sha256, pick_device  # noqa: E402
from train import load_config, train  # noqa: E402

VARIANTS = {
    "baseline (LayerNorm, SDPA attention)": {},
    "manual attention (should match baseline)": {"model.flash": False},
    "RMSNorm": {"model.norm": "rmsnorm"},
    "tied embeddings": {"model.tie_weights": True},
}


def ngram_baselines(text: str, split: float = 0.9) -> dict:
    """Add-one-smoothed unigram and bigram cross-entropy on the held-out tail (nats/char)."""
    cut = int(len(text) * split)
    train_t, val_t = text[:cut], text[cut:]
    vocab = sorted(set(text))
    V = len(vocab)
    uni = Counter(train_t)
    big = Counter(zip(train_t, train_t[1:]))
    ctx = Counter(train_t[:-1])
    n = len(train_t)
    uni_loss = -sum(math.log((uni[c] + 1) / (n + V)) for c in val_t) / len(val_t)
    big_loss = -sum(math.log((big[(a, b)] + 1) / (ctx[a] + V)) for a, b in zip(val_t, val_t[1:])) / (len(val_t) - 1)
    return {"unigram_nats": uni_loss, "bigram_nats": big_loss, "uniform_nats": math.log(V)}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/input.txt")
    p.add_argument("--config", default="configs/tiny.yaml")
    p.add_argument("--steps", type=int, default=1500)
    p.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    p.add_argument("--device", default=None)
    p.add_argument("--label", default=None)
    p.add_argument("--out-dir", default=os.path.join(ROOT, "benchmarks", "results"))
    a = p.parse_args()

    device = pick_device(a.device)
    text = open(a.data, encoding="utf-8").read()
    base = ngram_baselines(text)
    print(f"baselines (nats/char): uniform {base['uniform_nats']:.3f} | unigram {base['unigram_nats']:.3f} "
          f"| bigram {base['bigram_nats']:.3f}")

    results = {}
    for name, overrides in VARIANTS.items():
        losses = []
        for seed in a.seeds:
            cfg = load_config(a.config)
            cfg["train"].update(max_steps=a.steps, eval_interval=a.steps, eval_batches=50)
            for k, v in overrides.items():
                section, _, key = k.partition(".")
                cfg[section][key] = v
            with tempfile.TemporaryDirectory() as tmp:
                s = train(cfg, a.data, tmp, device=device, seed=seed, quiet=True)
            losses.append(s["final_val_loss"])
            print(f"  {name} seed={seed}: val_loss={s['final_val_loss']:.4f} ({s['tokens_per_sec'] or 0:,.0f} tok/s)")
        results[name] = {"val_loss": losses, "mean": statistics.fmean(losses),
                         "std": statistics.pstdev(losses) if len(losses) > 1 else 0.0,
                         "bits_per_char_mean": statistics.fmean(losses) / math.log(2)}

    env = collect_environment(device)
    label = a.label or f"{socket.gethostname().split('.')[0].lower()}-{device.split(':')[0]}"
    out = {"label": label, "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "environment": env,
           "study": {"steps": a.steps, "seeds": a.seeds, "config": a.config, "device": device,
                     "corpus_sha256": file_sha256(a.data), "corpus_chars": len(text),
                     "baselines": base, "variants": results}}
    os.makedirs(a.out_dir, exist_ok=True)
    path = os.path.join(a.out_dir, f"study-{label}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
