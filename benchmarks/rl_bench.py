"""Systems study of a mini RL post-training loop: rollout workers + learner + weight sync.

    python benchmarks/rl_bench.py                   # CPU: 3 rollout workers + a learner, ~15 minutes
    python benchmarks/rl_bench.py --quick --label my-laptop
    python benchmarks/report.py

The task has a checkable answer (add two numbers / copy a string); rollouts come from the
continuous-batching engine in ``dgpt_serving``; the learner is a PPO-style policy-gradient update
(DDP-capable); new weights reach the workers through shared memory. Everything below is measured on
real processes. Timing figures are the median of several repeats; accuracy figures are greedy
accuracy on a fixed held-out problem set, so each carries sampling noise of a couple of points.

"Utilization" here means the share of wall-clock time a side spends computing (workers: inside engine
steps; learner: inside the update and the weight publish). On CPU that is CPU-busy time, the same
quantity as accelerator utilization on a GPU, but the absolute levels are not GPU numbers.
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import statistics
import sys
import time


ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path[:0] = [os.path.join(ROOT, "src"), ROOT]

from dgpt_rl.loop import RLConfig, evaluate, make_eval_set, run_rl, warm_start  # noqa: E402
from envinfo import collect_environment  # noqa: E402


def table(title, columns, rows, note=""):
    return {"status": "ok", "title": title, "columns": columns, "rows": rows, "note": note}


def med(reports, key, scale=1.0, nd=1):
    vals = [r[key] for r in reports if r.get(key) is not None]
    return round(statistics.median(vals) * scale, nd) if vals else "n/a"


def pct(reports, key, nd=0):
    return med(reports, key, 100.0, nd)


def go(cfg: RLConfig, model, repeats: int) -> list[dict]:
    out = []
    for i in range(repeats):
        out.append(run_rl(RLConfig(**{**cfg.__dict__, "seed": cfg.seed}), model))
    return out


ADD = dict(task="add", block_size=32, max_new=16, sft_steps=1000)
COPY = dict(task="copy", block_size=48, max_new=24, sft_steps=80, long_fraction=0.15)


def run(quick: bool) -> dict:
    reps = 1 if quick else 3
    n_updates = 20 if quick else 40
    base = dict(workers=3, worker_threads=1, learner_threads=2, prompts_per_update=64, group_size=8, eval_every=10,
                eval_problems=300 if quick else 400)
    t_all = time.perf_counter()
    out: dict = {"setup": {"workers": base["workers"], "prompts_per_update": 64, "group_size": 8, "repeats": reps,
                           "updates_per_run": n_updates}}

    # ---- 1. does it learn, and does async learn as well as sync?
    rows = []
    gains = {"sync": [], "async": []}
    for seed in ([0] if quick else [0, 1, 2]):
        cfg0 = RLConfig(**{**base, **ADD, "seed": seed, "iterations": 40 if quick else 80})
        model = warm_start(cfg0)
        acc0 = evaluate(model, make_eval_set(cfg0), cfg0)
        for mode in ("sync", "async"):
            r = run_rl(RLConfig(**{**cfg0.__dict__, "mode": mode, "target_accuracy": acc0 + 0.05}), model)
            gains[mode].append(r["final_accuracy"] - r["initial_accuracy"])
            rows.append([seed, mode, round(r["initial_accuracy"] * 100, 1), round(r["final_accuracy"] * 100, 1),
                         round((r["final_accuracy"] - r["initial_accuracy"]) * 100, 1),
                         round(r["reward_first10"] * 100, 1), round(r["reward_last10"] * 100, 1),
                         "not reached" if r["time_to_target_s"] is None else round(r["time_to_target_s"], 2),
                         round(r["train_wall_s"], 1), round(r["staleness_mean"], 2)])
    for mode in ("sync", "async"):
        rows.append(["mean", mode, "", "", round(statistics.fmean(gains[mode]) * 100, 1), "", "", "", "", ""])
    out["learning"] = table(
        "Learning check: greedy accuracy on 400 held-out addition problems before and after RL (3 seeds)",
        ["seed", "mode", "accuracy before %", "accuracy after %", "change (points)", "sampled reward, first 10 updates %",
         "sampled reward, last 10 updates %", "seconds to +5 points", "training wall s", "mean staleness (versions)"], rows,
        "Same warm-started model and held-out set for both modes; sampling noise on 400 problems is about 2.5 points, so changes "
        "of a few points are suggestive and consistent signs across seeds are the evidence. 'Sampled reward' is the training "
        "batches' mean reward at temperature 1.")

    # ---- shared setup for the systems studies: the heavy-tailed copy task
    cfg_c = RLConfig(**{**base, **COPY, "iterations": n_updates})
    model_c = warm_start(cfg_c)
    comp = None

    def sys_row(label, reports):
        return [label, med(reports, "samples_per_s", 1, 0), med(reports, "updates_per_s", 1, 2), pct(reports, "worker_utilization"),
                pct(reports, "learner_utilization"), pct(reports, "learner_wait_fraction"), med(reports, "staleness_mean", 1, 2),
                med(reports, "staleness_max", 1, 0),
                round(100 * statistics.median(r["dropped_stale_samples"] / max(1, r["generated_samples"]) for r in reports), 1)]

    SYS_COLS = ["configuration", "samples/s generated", "updates/s", "worker busy %", "learner busy %", "learner waiting %",
                "staleness mean", "staleness max", "stale samples dropped %"]

    # ---- 2. sync vs async
    rows = []
    sync_reports = go(RLConfig(**{**cfg_c.__dict__, "mode": "sync"}), model_c, reps)
    rows.append(sys_row("sync", sync_reports))
    comp = sync_reports[0]["completion_len"]
    for s in ([2] if quick else [1, 2, 4]):
        rows.append(sys_row(f"async, max staleness {s}", go(RLConfig(**{**cfg_c.__dict__, "mode": "async", "max_staleness": s}),
                                                              model_c, reps)))
    out["sync_async"] = table(
        f"Sync vs async on a heavy-tailed task ({base['workers']} rollout workers, 1 learner, {n_updates} updates)",
        SYS_COLS, rows,
        f"Copy task: rollouts are 1-4 tokens for most prompts and 12-20 for 15%. Completion length across the run: median {comp['p50']}, "
        f"p90 {comp['p90']}, p99 {comp['p99']}, longest {comp['max']} tokens. Sync: the learner waits for the slowest worker, "
        "the workers wait for the update. Async: workers keep generating on the weights they last loaded; samples older than "
        "the staleness bound are dropped.")

    # ---- 3. straggler: one slow worker
    rows = []
    slow = (0, 3.0)
    rows.append(sys_row("sync, all workers equal", sync_reports))
    sr = go(RLConfig(**{**cfg_c.__dict__, "mode": "sync", "slow_worker": slow}), model_c, reps)
    rows.append(sys_row("sync, worker 0 is 3x slower", sr) )
    ar = go(RLConfig(**{**cfg_c.__dict__, "mode": "async", "max_staleness": 2, "slow_worker": slow}), model_c, reps)
    rows.append(sys_row("async (staleness 2), worker 0 is 3x slower", ar))
    out["straggler"] = table("A slow rollout worker (synthetic: every engine step of worker 0 takes 3x as long)", SYS_COLS, rows,
                             "Sync waits for the slow worker every update; async lets the fast workers keep producing and the "
                             "slow worker's samples arrive staler. The slowdown is injected with a sleep, not a real slow device.")

    # ---- 4. dispatch policy
    rows = []
    for policy in ("round_robin", "length_aware"):
        rs = go(RLConfig(**{**cfg_c.__dict__, "mode": "sync", "dispatch": policy}), model_c, reps)
        rows.append([policy, med(rs, "samples_per_s", 1, 0), med(rs, "updates_per_s", 1, 2), pct(rs, "tail_idle_fraction"),
                     pct(rs, "rollout_occupancy"), pct(rs, "worker_utilization")])
    out["dispatch"] = table("Where prompts go: round-robin vs length-aware (longest predicted answer first, onto the least-loaded worker)",
                            ["dispatch", "samples/s generated", "updates/s", "tail idle % (1 - mean/max worker time)",
                             "rollout batch occupancy %", "worker busy %"], rows,
                            "The predicted length is the length of the correct answer, known from the prompt; sampled completions "
                            "can still run longer. Occupancy = share of a job's requests still generating, averaged over engine "
                            "iterations: low values mean a few long rollouts run alone at the end of a job.")

    # ---- 5. learner batching
    rows = []
    for aware in (False, True):
        rs = go(RLConfig(**{**cfg_c.__dict__, "mode": "sync", "length_aware_batching": aware, "micro_batch": 32}), model_c, reps)
        rows.append(["length-aware (sorted)" if aware else "arrival order (shuffled)", pct(rs, "padding_fraction", 1),
                     med(rs, "update_ms", 1, 1), med(rs, "updates_per_s", 1, 2)])
    out["batching"] = table("Learner micro-batching: sorting samples by length before chunking",
                            ["micro-batches", "padding % of processed positions", "learner update ms", "updates/s"], rows,
                            "Micro-batches of 32 sequences; padding is positions computed for PAD tokens. The gradient is identical either way "
                            "(tested), only the cost differs.")

    # ---- 6. weight sync cost vs model size
    rows = []
    sizes = [("2 layers x 64", 2, 2, 64), ("4 layers x 128", 4, 4, 128)] + ([] if quick else [("6 layers x 256", 6, 8, 256)])
    for name, L, H, E in sizes:
        for workers in ([2] if quick else [2, 4]):
            cfg = RLConfig(**{**base, **COPY, "workers": workers, "n_layer": L, "n_head": H, "n_embd": E, "sft_steps": 0,
                              "iterations": 6, "eval_every": 6, "eval_problems": 8, "mode": "sync"})
            rs = go(cfg, warm_start(cfg), reps)
            iter_ms = 1000 / statistics.median(r["updates_per_s"] for r in rs)
            rows.append([name, f"{rs[0]['weights_bytes'] / 2**20:.2f}", workers, med(rs, "publish_ms", 1, 2), med(rs, "worker_load_ms", 1, 2),
                         med(rs, "worker_load_wait_ms", 1, 2), round(iter_ms, 0),
                         round(100 * statistics.median((r["publish_ms"] + r["worker_load_ms"]) / (1000 / r["updates_per_s"]) for r in rs), 2)])
    out["weightsync"] = table("Weight sync cost (shared-memory copy: learner publishes, each worker loads before its next job)",
                              ["model", "weights MiB", "rollout workers", "publish ms", "worker load ms (per job)",
                               "worker wait for the lock ms", "iteration ms", "publish + load as % of an iteration"], rows,
                              "Same-host copy bandwidth is the floor. Across machines this becomes a network broadcast (NCCL or a parameter "
                              "server) whose cost scales with weights MiB / link bandwidth; that is not measured here.")

    # ---- 7. data-parallel learner
    rows = []
    for world, threads in ((1, 2), (2, 1)):
        rs = go(RLConfig(**{**base, **ADD, "mode": "sync", "learner_world": world, "learner_threads": threads, "iterations": n_updates}),
                warm_start(RLConfig(**{**base, **ADD})), reps)
        rows.append([world, threads, med(rs, "update_ms", 1, 1), med(rs, "updates_per_s", 1, 2), pct(rs, "learner_utilization"),
                     round(statistics.median(r["final_accuracy"] for r in rs) * 100, 1)])
    out["ddp"] = table("Learner as DDP (gloo): 1 rank with 2 threads vs 2 ranks with 1 thread each",
                       ["learner ranks", "threads per rank", "update ms", "updates/s", "learner busy %", "accuracy after %"], rows,
                       "Each rank trains its length-sorted share of the batch; the gradient equals the single-process one (tested, "
                       "dgpt_rl/check.py). The total thread count is held equal.")
    out["seconds"] = round(time.perf_counter() - t_all, 1)
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--quick", action="store_true")
    p.add_argument("--label", default=None)
    p.add_argument("--out-dir", default=os.path.join(ROOT, "benchmarks", "results"))
    a = p.parse_args()
    label = a.label or f"{socket.gethostname().split('.')[0].lower()}-cpu"
    body = run(a.quick)
    result = {"label": label, "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "quick": a.quick,
              "environment": collect_environment("cpu"), "rl": body}
    os.makedirs(a.out_dir, exist_ok=True)
    path = os.path.join(a.out_dir, f"rl-{label}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    for key in ("learning", "sync_async", "straggler", "dispatch", "batching", "weightsync", "ddp"):
        v = body[key]
        print(f"\n== {v['title']}\n  " + " | ".join(v["columns"]))
        for row in v["rows"]:
            print("  " + " | ".join(str(c) for c in row))
    print(f"\nwrote {path} ({body['seconds']}s)")


if __name__ == "__main__":
    main()
