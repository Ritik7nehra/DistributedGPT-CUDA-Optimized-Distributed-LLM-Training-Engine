"""Serving benchmarks: continuous batching, paged KV cache, prefix caching, replicas.

    python benchmarks/serving_bench.py                  # best device, full scenarios
    python benchmarks/serving_bench.py --quick --device cpu --label my-laptop
    python benchmarks/report.py                         # JSON -> RESULTS.md

Method. Requests arrive as a Poisson process with heavy-tailed prompt/output lengths. The engine
runs the *real model* on the real device; each iteration's measured, device-synchronised duration
advances a virtual clock (idle time is skipped, not slept). Latencies are therefore real compute
time plus queueing, with no wall-clock sleeping. Replicas are simulated as running in parallel on
separate devices (each has its own clock). Arrival rates are expressed relative to what a
one-request-at-a-time server can sustain on *this* machine, so the load is comparable across devices.

Baselines: "sequential" is one request at a time (what the single-request API does);
"static" admits a batch only when the previous batch has fully finished (head-of-line blocking).
vLLM / Hugging Face are not compared: they need their own installs and a GPU, and this repository's
model is a small from-scratch GPT, not a checkpoint they can load.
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

from dgpt_serving.cluster import simulate  # noqa: E402
from dgpt_serving.engine import Engine, EngineConfig, Request  # noqa: E402
from dgpt_serving.metrics import percentile  # noqa: E402
from dgpt_serving.workload import WorkloadConfig, generate  # noqa: E402
from envinfo import collect_environment, pick_device, sync  # noqa: E402
from model import GPT, GPTConfig  # noqa: E402

MODEL = dict(vocab_size=96, block_size=128, n_layer=4, n_head=4, n_embd=128, dropout=0.0)


def ms(x):
    return None if x is None else round(x * 1000, 1)


def table(title, columns, rows, note=""):
    return {"status": "ok", "title": title, "columns": columns, "rows": rows, "note": note}


def make_engine(model, **kw):
    cfg = dict(block_size=16, num_blocks=512, max_num_seqs=16)
    cfg.update(kw)
    return Engine(model, EngineConfig(**cfg))


def calibrate(model, wl: WorkloadConfig, repeats: int = 7) -> float:
    """Requests/s a one-request-at-a-time server sustains on this machine for this workload shape.

    Two throwaway requests warm the allocator and kernels, then the median of ``repeats`` timed
    requests is used: a single cold request badly misjudges the capacity, and every offered load in
    the benchmark is a multiple of this number.
    """
    def one() -> float:
        req = Request(0, [1] * int(wl.prompt_mean), int(wl.output_mean))
        eng = make_engine(model, max_num_seqs=1, policy="static")
        eng.add_request(req, 0.0)
        return simulate([req], [eng])["makespan_s"]

    for _ in range(2):
        one()
    times = sorted(one() for _ in range(repeats))
    return 1.0 / times[len(times) // 2]


@torch.no_grad()
def generate_baseline(model, requests, device):
    """The repository's existing path: ``GPT.generate`` (KV cache) one request at a time, in arrival order.

    ``generate`` returns only when a request is complete, so first-token and per-token latency are not
    observable for it (reported as n/a).
    """
    clock, finish, tokens = 0.0, [], 0
    first_arrival = min(r.arrival for r in requests)
    for r in sorted(requests, key=lambda r: r.arrival):
        idx = torch.tensor([r.prompt], dtype=torch.long, device=device)
        sync(device)
        t = time.perf_counter()
        model.generate(idx, r.max_new_tokens, temperature=0, use_cache=True)
        sync(device)
        clock = max(clock, r.arrival) + (time.perf_counter() - t)
        finish.append(clock - r.arrival)
        tokens += r.max_new_tokens
    return ["GPT.generate (the existing path), one at a time", len(requests), round(tokens / (clock - first_arrival), 0),
            "n/a", "n/a", "n/a", "n/a", ms(percentile(finish, 99)), 0]


def row_for(name, res, eng_metrics=None):
    return [name, res["finished"], round(res["throughput_tok_s"], 0), ms(res["ttft_p50"]), ms(res["ttft_p99"]),
            ms(res["itl_p50"]), ms(res["itl_p99"]), ms(res["e2e_p99"]), res["preemptions"]]


LAT_COLS = ["finished", "tok/s", "TTFT p50 ms", "TTFT p99 ms", "ITL p50 ms", "ITL p99 ms", "e2e p99 ms", "preempted"]


def run(device: str, quick: bool) -> dict:
    torch.manual_seed(0)
    model = GPT(GPTConfig(**MODEL)).to(device).eval()
    n = 24 if quick else 96
    base = WorkloadConfig(n_requests=n, prompt_mean=24, output_mean=24, max_total=MODEL["block_size"], seed=1)
    cap = calibrate(model, base)
    out = {"calibration": {"sequential_capacity_req_s": cap}}

    # 1. policies at 3x the sequential capacity
    rows = []
    wl = WorkloadConfig(**{**base.__dict__, "rate": 3 * cap})
    rows.append(generate_baseline(model, generate(wl), device))
    for name, kw in [("sequential (1 request at a time)", dict(max_num_seqs=1, policy="static")),
                     ("static batching (8)", dict(max_num_seqs=8, policy="static")),
                     ("continuous batching (8)", dict(max_num_seqs=8)),
                     ("continuous batching (16)", dict(max_num_seqs=16))]:
        reqs = generate(wl)
        res = simulate(reqs, [make_engine(model, **kw)])
        rows.append(row_for(name, res))
    out["policies"] = table(f"Scheduling policy at 3x sequential capacity ({3 * cap:.1f} req/s, {n} requests)",
                            ["policy"] + LAT_COLS, rows,
                            "Same requests and model in every row. ITL = gap between consecutive tokens of a request. The first row is the repository's existing GPT.generate called once per request; the second is the engine restricted to one request at a time, which isolates the engine's own overhead from the benefit of batching.")

    # 2. load sweep
    rows = []
    for mult in ([0.5, 2] if quick else [0.25, 0.5, 1, 2, 4]):
        for name, kw in [("static (8)", dict(max_num_seqs=8, policy="static")), ("continuous (8)", dict(max_num_seqs=8))]:
            res = simulate(generate(WorkloadConfig(**{**base.__dict__, "rate": mult * cap})), [make_engine(model, **kw)])
            rows.append([f"{mult}x", name, round(res["throughput_tok_s"], 0), ms(res["ttft_p50"]), ms(res["ttft_p99"]),
                         ms(res["itl_p99"]), ms(res["e2e_p99"])])
    out["load_sweep"] = table("Load sweep: offered load as a multiple of sequential capacity",
                              ["load", "policy", "tok/s", "TTFT p50 ms", "TTFT p99 ms", "ITL p99 ms", "e2e p99 ms"], rows,
                              "Below capacity the policies are close; the gap opens as the queue builds.")

    # 3. paged vs contiguous at a fixed KV-memory budget
    budget = 1024  # token slots shared by every row
    rows = []
    wl = WorkloadConfig(**{**base.__dict__, "rate": 40 * cap})  # a burst, so memory rather than arrivals limits the batch
    for bs in ([8, 128] if quick else [4, 8, 16, 32, 64, 128]):
        eng = make_engine(model, block_size=bs, num_blocks=budget // bs, max_num_seqs=64, enable_prefix_cache=False)
        res = simulate(generate(wl), [eng])
        m = eng.metrics()
        label = f"{bs}" + (" (= contiguous: one block per sequence)" if bs == MODEL["block_size"] else "")
        rows.append([label, budget // bs, round(m["mean_decode_batch"], 2), round(m["mean_fragmentation"] * 100, 1),
                     round(res["throughput_tok_s"], 0), ms(res["ttft_p99"]), res["preemptions"]])
    out["paging"] = table(f"Paged vs contiguous KV cache, fixed budget of {budget} token slots",
                          ["block size", "blocks", "mean running batch", "internal fragmentation %", "tok/s",
                           "TTFT p99 ms", "preempted"], rows,
                          "A contiguous cache reserves a whole context per request, so memory (not compute) caps the batch. "
                          "Internal fragmentation = allocated slots holding no token / allocated slots, averaged over iterations. "
                          "Preemptions appear when the cache fills while sequences grow (the batch was admitted on prompt size alone). "
                          "tok/s is one wall-clock run per row, so small differences between rows are timing noise; "
                          "the running batch and fragmentation columns follow from the scheduling decisions.")

    # 4. prefix caching
    rows = []
    wl = WorkloadConfig(**{**base.__dict__, "rate": 3 * cap, "shared_prefix_fraction": 0.8, "n_shared_prefixes": 2,
                           "shared_prefix_len": 48})
    for on in (False, True):
        eng = make_engine(model, enable_prefix_cache=on, max_num_seqs=8)
        res = simulate(generate(wl), [eng])
        m = eng.metrics()
        rows.append(["on" if on else "off", round(m["prefix_hit_rate"] * 100, 1), m["prefill_tokens"] - m["prefill_cached_tokens"],
                     round(res["throughput_tok_s"], 0), ms(res["ttft_p50"]), ms(res["ttft_p99"])])
    out["prefix"] = table("Prefix caching, 80% of requests share one of two 48-token system prompts",
                          ["prefix cache", "prompt tokens served from cache %", "prompt tokens computed", "tok/s",
                           "TTFT p50 ms", "TTFT p99 ms"], rows,
                          "A hit skips the model's work for the shared blocks (compare 'prompt tokens computed'). How much that "
                          "shortens a request depends on how large prefill is next to decoding on the device; one run per row.")

    # 5. replicas and load balancing (load grows with the replica count)
    rows = []
    for replicas in ([1, 2] if quick else [1, 2, 4]):
        for policy in (["round_robin", "prefix_affinity"] if quick else ["round_robin", "least_loaded", "prefix_affinity"]):
            if replicas == 1 and policy != "round_robin":
                continue
            wl = WorkloadConfig(**{**base.__dict__, "n_requests": n * replicas, "rate": 3 * cap * replicas,
                                   "shared_prefix_fraction": 0.8, "n_shared_prefixes": 4, "shared_prefix_len": 48})
            engines = [make_engine(model, max_num_seqs=8) for _ in range(replicas)]
            res = simulate(generate(wl), engines, policy)
            hit = sum(r["prefix_hit_rate"] for r in res["replicas"]) / replicas
            spread = max(r["requests"] for r in res["replicas"]) / max(1, min(r["requests"] for r in res["replicas"]))
            rows.append([replicas, policy if replicas > 1 else "-", round(res["throughput_tok_s"], 0), ms(res["ttft_p50"]),
                         ms(res["ttft_p99"]), round(hit * 100, 1), round(spread, 2)])
    out["cluster"] = table("Replicas behind a load balancer (offered load scales with replicas; 80% shared prefixes)",
                           ["replicas", "balancer", "tok/s", "TTFT p50 ms", "TTFT p99 ms", "prefix hit %", "request imbalance (max/min)"],
                           rows, "Replicas are simulated as parallel devices, each with its own clock. Every replica's cache is large "
                           "enough to hold every shared prefix, so prefix_affinity has little hit rate to gain here and its hashing "
                           "can unbalance the replicas (request imbalance column); one run per row.")
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--device", default=None)
    p.add_argument("--quick", action="store_true")
    p.add_argument("--label", default=None)
    p.add_argument("--out-dir", default=os.path.join(ROOT, "benchmarks", "results"))
    a = p.parse_args()
    device = pick_device(a.device)
    env = collect_environment(device)
    label = a.label or f"{socket.gethostname().split('.')[0].lower()}-{device.split(':')[0]}"
    t = time.perf_counter()
    result = {"label": label, "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "quick": a.quick, "environment": env,
              "serving": {"model": MODEL, **run(device, a.quick), "seconds": round(time.perf_counter() - t, 1)}}
    os.makedirs(a.out_dir, exist_ok=True)
    path = os.path.join(a.out_dir, f"serving-{label}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    for key, v in result["serving"].items():
        if isinstance(v, dict) and v.get("status") == "ok":
            print(f"\n== {v['title']}\n  " + " | ".join(v["columns"]))
            for row in v["rows"]:
                print("  " + " | ".join(str(c) for c in row))
    print(f"\nwrote {path} ({result['serving']['seconds']}s)")


if __name__ == "__main__":
    main()
