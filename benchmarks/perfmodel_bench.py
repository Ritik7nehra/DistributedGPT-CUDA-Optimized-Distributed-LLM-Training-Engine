"""Fit a communication model, predict DDP vs FSDP step time and memory, and check the prediction.

    python benchmarks/perfmodel_bench.py                  # NCCL when >= 2 GPUs, otherwise Gloo on CPU
    python benchmarks/perfmodel_bench.py --quick --label my-laptop
    python benchmarks/report.py

What is checked
  1. alpha-beta fits of all-reduce / all-gather / reduce-scatter, including a hold-out test:
     fit on every other message size, then predict the sizes that were left out
  2. step time: compute time of one process at the per-rank batch (measured) + modelled
     communication -> lower/upper bounds for DDP and FSDP; compared with really running them
  3. which strategy is faster: the model's pick against the measurement
  4. memory: bytes of weights + gradients + optimizer state each rank really holds vs the model

The model's inputs are measured; its outputs are never tuned to the outcome, and every row says
where the measurement landed (inside, below or above the bounds) and by how much it missed.
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import sys
import time

import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path[:0] = [os.path.join(ROOT, "src"), ROOT]

from dgpt_perf import measure  # noqa: E402
from dgpt_perf.commmodel import fit_alpha_beta, log_sizes  # noqa: E402
from dgpt_perf.stepmodel import (  # noqa: E402
    ddp_comm_time, ddp_peak_bytes, ddp_persistent_bytes, fsdp_collective_count, fsdp_comm_time, fsdp_peak_bytes,
    fsdp_persistent_bytes, judge, model_shape, predict_ddp_step, predict_fsdp_step,
)
from envinfo import collect_environment  # noqa: E402
from model import GPTConfig  # noqa: E402

SIZES = {"tiny": dict(n_layer=4, n_head=4, n_embd=128, block_size=128),
         "small": dict(n_layer=6, n_head=6, n_embd=384, block_size=256),
         "medium": dict(n_layer=12, n_head=12, n_embd=768, block_size=512)}
BATCH = 8


def ms(x):
    return None if x is None else round(x * 1000, 3)


def pct(x):
    return None if x is None else round(x * 100, 1)


def mib(x):
    return None if x is None else round(x / 2**20, 2)


def table(title, columns, rows, note=""):
    return {"status": "ok", "title": title, "columns": columns, "rows": rows, "note": note}


def run(quick: bool) -> dict:
    cuda_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    worlds = [2] if quick else [2, 4]
    worlds = [w for w in worlds if w <= cuda_gpus] if cuda_gpus >= 2 else worlds
    sizes = log_sizes(1 << 10, 1 << 24 if quick else 1 << 26, per_octave=1 if quick else 2)
    cpu_cores = os.cpu_count() or 1
    out: dict = {"worlds": worlds}

    # ------------------------------------------------------------------ 1. collective fits
    fits, fit_rows, hold_rows, raw = {}, [], [], {}
    for world in worlds:
        threads = max(1, min(4, cpu_cores // world))
        comm = measure.run_comm_bench(world, sizes, reps=9 if quick else 15, threads=threads)
        raw[str(world)] = comm
        backend = {"nccl": "NCCL", "gloo": "Gloo (CPU)"}[comm["backend"]]
        for op, d in comm["ops"].items():
            fit = fit_alpha_beta(d["bytes"], d["median_s"])
            fits[(world, op)] = fit
            fit_rows.append([backend, world, op, round(fit.alpha * 1e6, 1), round(fit.beta / 1e9, 2),
                             pct(fit.mean_rel_err), pct(fit.max_rel_err)])
            train_x, train_t = d["bytes"][0::2], d["median_s"][0::2]
            test_x, test_t = d["bytes"][1::2], d["median_s"][1::2]
            h = fit_alpha_beta(train_x, train_t)
            errs = [abs(h.time(x) - t) / t for x, t in zip(test_x, test_t)]
            hold_rows.append([backend, world, op, len(train_x), len(test_x), pct(sum(errs) / len(errs)), pct(max(errs))])
    out["comm_fit"] = table("Collective cost model: time = alpha + bytes / beta (one fit per operation and world size)",
                            ["backend", "world", "operation", "alpha (us)", "beta (GB/s)", "mean rel. error %",
                             "max rel. error %"], fit_rows,
                            "Fitted to the median of repeated timings on message sizes from 1 KiB up; the bytes are the whole "
                            "tensor (all-reduce: the tensor; all-gather: the gathered result; reduce-scatter: the input).")
    out["comm_holdout"] = table("Hold-out check: fit on every other message size, predict the rest",
                                ["backend", "world", "operation", "fit points", "held-out points", "mean rel. error %",
                                 "max rel. error %"], hold_rows,
                                "Errors on points the fit never saw; a model that only memorised its inputs would fail here.")
    out["comm_raw"] = raw

    # ------------------------------------------------------------------ 2/3/4. step time, ordering, memory
    names = ["tiny"] if quick else (["tiny", "small", "medium"] if cuda_gpus >= 2 else ["tiny", "small"])
    step_rows, order_rows, mem_rows = [], [], []
    for name in names:
        cfg = GPTConfig(vocab_size=96, dropout=0.0, **SIZES[name])
        shape = model_shape(cfg)
        steps = 8 if quick else 12
        for world in worlds:
            threads = max(1, min(4, cpu_cores // world))
            t_single = measure.run_step_bench("single", 1, SIZES[name], BATCH, steps=steps, threads=threads)["median_step_s"]
            t_concurrent = measure.run_step_bench("independent", world, SIZES[name], BATCH, steps=steps,
                                                  threads=threads)["median_step_s"]
            results = {}
            for strategy in ("ddp", "fsdp"):
                real = measure.run_step_bench(strategy, world, SIZES[name], BATCH, steps=steps, threads=threads)
                if strategy == "ddp":
                    comm = ddp_comm_time(shape, fits[(world, "all_reduce")])
                    pred, pred_idle = predict_ddp_step(t_concurrent, comm), predict_ddp_step(t_single, comm)
                else:
                    comm = fsdp_comm_time(shape, fits[(world, "all_gather")], fits[(world, "reduce_scatter")])
                    pred, pred_idle = predict_fsdp_step(t_concurrent, comm), predict_fsdp_step(t_single, comm)
                j, j_idle = judge(real["median_step_s"], pred), judge(real["median_step_s"], pred_idle)
                backend = {"nccl": "NCCL", "gloo": "Gloo (CPU)"}[real["backend"]]
                step_rows.append([name, f"{shape.total / 1e6:.2f}M", strategy.upper(), world, backend, ms(t_single),
                                  ms(t_concurrent), ms(comm), ms(pred["lower"]), ms(pred["upper"]), ms(real["median_step_s"]),
                                  j["where"], pct(j["error_vs_bounds"]), pct(j["error_vs_midpoint"]),
                                  pct(j_idle["error_vs_bounds"]), ms(max(0.0, real["median_step_s"] - pred["upper"]))])
                results[strategy] = {"real": real, "pred": pred}
                # memory: every rank's real persistent bytes (rank 0 is the largest shard)
                real_state = max(sum(r["state"].values()) for r in real["ranks"])
                if strategy == "ddp":
                    model_bytes, naive = ddp_persistent_bytes(shape), None
                    peak_model = ddp_peak_bytes(cfg, shape, BATCH)
                else:
                    model_bytes = fsdp_persistent_bytes(shape, world, 0)
                    naive = fsdp_persistent_bytes(shape, world, padded=False)
                    peak_model = fsdp_peak_bytes(cfg, shape, world, BATCH)
                peaks = [r["peak_bytes"] for r in real["ranks"] if r["peak_bytes"]]
                mem_rows.append([name, strategy.upper(), world, mib(real_state), mib(model_bytes),
                                 pct((model_bytes - real_state) / real_state),
                                 "n/a" if naive is None else f"{mib(naive)} ({pct((naive - real_state) / real_state)}%)",
                                 mib(peak_model), mib(max(peaks)) if peaks else "n/a (CPU: no allocator peak)",
                                 pct((peak_model - max(peaks)) / max(peaks)) if peaks else "n/a"])
            ddp_mid = (results["ddp"]["pred"]["lower"] + results["ddp"]["pred"]["upper"]) / 2
            fsdp_mid = (results["fsdp"]["pred"]["lower"] + results["fsdp"]["pred"]["upper"]) / 2
            ddp_real, fsdp_real = results["ddp"]["real"]["median_step_s"], results["fsdp"]["real"]["median_step_s"]
            pred_pick = "DDP" if ddp_mid < fsdp_mid else "FSDP"
            real_pick = "DDP" if ddp_real < fsdp_real else "FSDP"
            fsdp_excess = max(0.0, fsdp_real - results["fsdp"]["pred"]["upper"])
            order_rows.append([name, world, fsdp_collective_count(shape), ms(ddp_mid), ms(fsdp_mid), pred_pick,
                               ms(ddp_real), ms(fsdp_real), real_pick, "yes" if pred_pick == real_pick else "NO",
                               ms(fsdp_excess / fsdp_collective_count(shape))])
    if not quick:  # a world size that does not divide the tensor shapes: FSDP2 pads, and a naive 16P/world misses it
        shape, cfg = model_shape(GPTConfig(vocab_size=96, dropout=0.0, **SIZES["tiny"])), GPTConfig(vocab_size=96, dropout=0.0, **SIZES["tiny"])
        w3 = measure.run_step_bench("fsdp", 3, SIZES["tiny"], BATCH, steps=3, threads=max(1, min(4, cpu_cores // 3)))
        real_state = max(sum(r["state"].values()) for r in w3["ranks"])
        model_bytes, naive = fsdp_persistent_bytes(shape, 3, 0), fsdp_persistent_bytes(shape, 3, padded=False)
        mem_rows.append(["tiny", "FSDP", 3, mib(real_state), mib(model_bytes), pct((model_bytes - real_state) / real_state),
                         f"{mib(naive)} ({pct((naive - real_state) / real_state)}%)", mib(fsdp_peak_bytes(cfg, shape, 3, BATCH)),
                         "n/a (CPU: no allocator peak)", "n/a"])

    out["step_time"] = table(
        f"Step time: predicted bounds vs measured (per-rank batch {BATCH} sequences)",
        ["model", "params", "strategy", "world", "backend", "1-process compute ms", "W-process compute ms (no comm)",
         "modelled comm ms", "lower bound ms", "upper bound ms", "measured ms", "measured is", "miss vs bounds %",
         "midpoint error %", "miss % if 1-process compute were used", "excess over upper bound ms"], step_rows,
        "Bounds use the W-process compute time: W processes each training their own copy with no communication, so the "
        "cores and memory bandwidth are shared exactly as in the real run. The 1-process figure (an idle chip) is what a "
        "naive model would use; its miss is the last column. lower/upper = communication fully hidden / not hidden at all "
        "(DDP can hide it only behind backward, FSDP behind all compute). 'miss vs bounds' is 0 inside the bounds, otherwise "
        "the distance to the nearer bound as a share of the measurement; 'midpoint error' is signed (positive = the "
        "midpoint over-predicts). On GPUs the two compute columns should agree; on CPU they differ because ranks share a chip.")
    out["ordering"] = table("Which strategy is faster: model vs measurement",
                            ["model", "world", "FSDP collectives/step", "DDP midpoint ms", "FSDP midpoint ms", "model picks",
                             "DDP measured ms", "FSDP measured ms", "measured faster", "model right?",
                             "FSDP time beyond its upper bound, per collective ms"], order_rows,
                            "The last column is what the model does not explain about FSDP: its measured step minus the upper "
                            "bound, spread over its collectives (Python-side unshard/reshard work, parameter copies, hooks).")
    out["memory"] = table("Per-rank memory: model vs measured",
                          ["model", "strategy", "world", "measured weights+grads+optimizer MiB", "model MiB", "model error %",
                           "naive 16P/world MiB (error)", "model peak MiB", "measured peak MiB", "peak error %"], mem_rows,
                          "Measured = bytes of the local shard of every parameter, gradient and AdamW moment after training "
                          "steps (largest rank). Peak (activations + transient unsharded blocks) can only be measured through "
                          "a CUDA allocator, so on CPU it is a prediction without a check.")
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--quick", action="store_true")
    p.add_argument("--label", default=None)
    p.add_argument("--out-dir", default=os.path.join(ROOT, "benchmarks", "results"))
    a = p.parse_args()
    device = "cuda" if torch.cuda.is_available() and torch.cuda.device_count() >= 2 else "cpu"  # NCCL needs 2+ GPUs; else Gloo on CPU
    label = a.label or f"{socket.gethostname().split('.')[0].lower()}-{device.split(':')[0]}"
    t = time.perf_counter()
    body = run(a.quick)
    result = {"label": label, "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "quick": a.quick,
              "environment": collect_environment(device),
              "perfmodel": {**body, "seconds": round(time.perf_counter() - t, 1)}}
    os.makedirs(a.out_dir, exist_ok=True)
    path = os.path.join(a.out_dir, f"perfmodel-{label}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    for key in ("comm_fit", "comm_holdout", "step_time", "ordering", "memory"):
        v = body[key]
        print(f"\n== {v['title']}\n  " + " | ".join(v["columns"]))
        for row in v["rows"]:
            print("  " + " | ".join(str(c) for c in row))
    print(f"\nwrote {path} ({result['perfmodel']['seconds']}s)")


if __name__ == "__main__":
    main()
