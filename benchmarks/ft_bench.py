"""Fault-tolerance benchmark: inject failures into a real multi-process training job and measure recovery.

    python benchmarks/ft_bench.py            # Gloo on CPU (or NCCL when >= world GPUs)
    python benchmarks/ft_bench.py --quick --label my-laptop
    python benchmarks/report.py

For every scenario the job is a real DDP run (``dgpt_ft.worker``), the failure is injected into one
rank at a known step, and the supervisor detects it and restarts from the newest committed checkpoint.
What is reported is measured: detection latency (from the instant the fault fired), the step the job
resumed at, how many steps had to be recomputed, the time from detection to the first step of the
restarted job, and whether the final loss curve equals the uninterrupted run's, step for step.
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import statistics
import sys
import tempfile
import time

import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path[:0] = [os.path.join(ROOT, "src"), ROOT]

from dgpt_ft.faults import Fault  # noqa: E402
from dgpt_ft.supervisor import Supervisor  # noqa: E402
from dgpt_ft.worker import FTConfig  # noqa: E402
from envinfo import collect_environment  # noqa: E402


def table(title, columns, rows, note=""):
    return {"status": "ok", "title": title, "columns": columns, "rows": rows, "note": note}


def r3(x):
    return None if x is None else round(x, 3)


def go(cfg, faults=(), **kw):
    with tempfile.TemporaryDirectory() as d:
        return Supervisor(cfg, d, list(faults), **kw).run()


def recovery_row(name, fault_text, r, base_curve):
    first = r["attempts"][0]
    diff = max(abs(a - b) for a, b in zip(r["curve"], base_curve)) if len(r["curve"]) == len(base_curve) else None
    detected = {"exit": "process exit", "heartbeat_timeout": "heartbeat timeout"}.get(first.get("kind"), "-")
    if first.get("kind") == "exit" and first.get("detail") and "exit code 1" in first["detail"][0] and "backstop" in name:
        detected = "collective timeout (a peer's error)"
    return [name, fault_text, detected, r3(first.get("detect_latency_s")), first.get("resumed_at_step"),
            r["recomputed_steps"], r3(first.get("recovery_s")), r["restarts"], r3(r["wall_s"]),
            "n/a" if diff is None else f"{diff:.1e}",
            "n/a" if diff is None else ("yes, exactly" if diff == 0.0 else "to float rounding (< 1e-6)" if diff < 1e-6 else "NO")]


def run(quick: bool) -> dict:
    steps, every = (30, 5) if quick else (60, 10)
    mid = steps // 2 + 3  # a step not on a checkpoint boundary, so some work is genuinely lost
    cfg = FTConfig(world=2, steps=steps, ckpt_every=every)
    t_all = time.perf_counter()
    base = go(cfg)
    assert base["completed"], "the uninterrupted baseline did not finish"
    loss_gain = base["curve"][0] - base["curve"][-1]
    out = {"job": {"world": 2, "steps": steps, "checkpoint_every": every, "model": {k: getattr(cfg, k) for k in ("n_layer", "n_head", "n_embd", "block_size", "vocab")},
                   "loss_first": base["curve"][0], "loss_last": base["curve"][-1], "baseline_wall_s": base["wall_s"],
                   "checkpoint_write_ms": 1000 * statistics.median(base["checkpoint_seconds"])}}

    scenarios = [
        ("rank killed", f"SIGKILL rank 1 at step {mid}", [Fault("kill", 1, mid)], {}, cfg),
        ("rank raises", f"exception in rank 0 at step {mid}", [Fault("exception", 0, mid)], {}, cfg),
        ("rank hangs (heartbeat)", f"rank 1 stops before backward at step {mid}", [Fault("hang", 1, mid)], {"hb_timeout": 3.0}, cfg),
        ("rank hangs (timeout backstop)", f"same, heartbeats off, collective timeout 8 s", [Fault("hang", 1, mid)],
         {"hb_timeout": None}, FTConfig(**{**cfg.to_dict(), "collective_timeout_s": 8.0})),
        ("killed while checkpointing", f"rank 0 dies between the two files of the step-{(mid // every) * every + every - 1} checkpoint",
         [Fault("kill_in_checkpoint", 0, (mid // every) * every + every - 1)], {}, cfg),
        ("two failures", f"kill rank 1 at step {steps // 4}, kill rank 0 at step {steps - 5} of the restarted run",
         [Fault("kill", 1, steps // 4), Fault("kill", 0, steps - 5, attempt=1)], {}, cfg),
    ]
    rows = []
    for name, text, faults, kw, c in scenarios:
        r = go(c, faults, **kw)
        rows.append(recovery_row(name, text, r, base["curve"]))
        if name == "rank hangs (heartbeat)":
            out["hang_diagnosis"] = {"injected_rank": 1, "suspected_ranks": r["attempts"][0].get("ranks"),
                                     "detect_latency_s": r["attempts"][0].get("detect_latency_s")}
    cfg3 = FTConfig(**{**cfg.to_dict(), "world": 3})
    base3 = go(cfg3)
    rows.append(recovery_row("rank killed, 3 ranks", f"SIGKILL rank 2 at step {mid} (own 3-rank baseline)", go(cfg3, [Fault("kill", 2, mid)]),
                             base3["curve"]))
    out["recovery"] = table(
        f"Failure injection into a {cfg.world}-rank DDP job ({steps} steps, checkpoint every {every})",
        ["scenario", "injected fault", "detected by", "detection latency s", "resumed at step", "steps recomputed",
         "detect -> first step of restart s", "restarts", "job wall s", "max |loss diff| vs uninterrupted", "identical curve"],
        rows,
        "Detection latency is measured from the instant the fault fired. 'Steps recomputed' is work the failed attempt had "
        "done after its last committed checkpoint. 'Identical curve' compares the per-step global loss of the finished job "
        "with an uninterrupted run (data is a function of step and rank; weights and optimizer state come from the checkpoint). "
        "With 3 ranks the curves agree to float rounding rather than exactly. Probable cause, not isolated by an experiment: float "
        "addition is not associative, a 3-rank ring all-reduce adds in an order that depends on where each element sits in the "
        "gradient buffer, and DDP lays that buffer out differently in the first iteration after a restart; a 2-rank sum is "
        "commutative, so it is unaffected.")

    # checkpoint interval: what a failure costs vs what checkpointing costs
    rows = []
    for k in ([5, 15] if quick else [5, 10, 20]):
        c = FTConfig(**{**cfg.to_dict(), "ckpt_every": k})
        clean = go(c)
        failed = go(c, [Fault("kill", 1, mid)])
        rows.append([k, r3(1000 * statistics.median(clean["checkpoint_seconds"])), len(clean["checkpoint_seconds"]),
                     failed["attempts"][0].get("resumed_at_step"), failed["recomputed_steps"],
                     "yes, exactly" if failed["curve"] == base["curve"] else "NO"])
    out["interval"] = table(f"Checkpoint interval vs work lost to one failure at step {mid}",
                            ["checkpoint every N steps", "write time ms (median)", "checkpoints written", "resumed at step",
                             "steps recomputed", "identical curve"], rows,
                            "A shorter interval loses less work per failure and pays the write time more often.")

    # straggler telemetry
    on, off, extra = steps // 3, steps // 3 + max(6, steps // 4), 0.06
    r = go(cfg, [Fault("slow", 1, on, until_step=off, seconds=extra)])
    ev = r["straggler_events"]
    flag = next((e for e in ev if e["event"] == "straggler"), None)
    rec = next((e for e in ev if e["event"] == "recovered"), None)
    normal = [min(t) for t in r["fwd_times"][:on]]
    out["straggler"] = table(
        "Straggler telemetry (per-rank forward time, leave-one-out median, threshold 1.5x for 3 steps)",
        ["injected", "normal forward ms (median)", "slow rank's forward ms (median over the window)", "flagged rank",
         "steps from onset to flag", "recovered at step", "alarms in the uninterrupted baseline", "restarts"],
        [[f"rank 1 +{extra * 1000:.0f} ms/step, steps {on}-{off}", r3(1000 * statistics.median(normal)),
          r3(1000 * statistics.median(t[1] for t in r["fwd_times"][on:off + 1])),
          flag["rank"] if flag else "none", (flag["step"] - on + 1) if flag else "never",
          rec["step"] if rec else "never", len(base["straggler_events"]), r["restarts"]]],
        "Forward time is used because it contains no collective: step time as a whole is the same on every rank, since fast ranks "
        "wait for the slow one inside the gradient all-reduce. 'Steps from onset to flag' counts the first slow step as 1.")
    out["seconds"] = round(time.perf_counter() - t_all, 1)
    out["loss_gain"] = loss_gain
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--quick", action="store_true")
    p.add_argument("--label", default=None)
    p.add_argument("--out-dir", default=os.path.join(ROOT, "benchmarks", "results"))
    a = p.parse_args()
    device = "cuda" if torch.cuda.is_available() and torch.cuda.device_count() >= 2 else "cpu"
    label = a.label or f"{socket.gethostname().split('.')[0].lower()}-{device}"
    body = run(a.quick)
    result = {"label": label, "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "quick": a.quick,
              "environment": collect_environment(device), "faulttol": body}
    os.makedirs(a.out_dir, exist_ok=True)
    path = os.path.join(a.out_dir, f"ft-{label}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    for key in ("recovery", "interval", "straggler"):
        v = body[key]
        print(f"\n== {v['title']}\n  " + " | ".join(v["columns"]))
        for row in v["rows"]:
            print("  " + " | ".join(str(c) for c in row))
    print(f"\nwrote {path} ({body['seconds']}s)")


if __name__ == "__main__":
    main()
