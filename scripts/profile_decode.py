"""Where does a decode step spend its time?  Profiles dynamic-KV, static-cache and CUDA-graph decoding.

    python scripts/profile_decode.py --size small --batch 1 --new 64 --label t4
    python scripts/profile_decode.py --device cuda --trace      # also write Chrome/Perfetto traces

Per variant it reports, for the same prompt:
  * wall ms per step        timed WITHOUT the profiler (the profiler perturbs host-side timing)
  * launches per step       host-side CUDA launch calls (cudaLaunchKernel / cudaGraphLaunch ...)
  * device ops per step     kernels + copies the GPU actually ran
  * GPU busy ms per step    sum of device-op durations, and the idle share of the wall time
  * aten calls per step     framework dispatches (the Python/host cost, also meaningful on CPU)
  * the top kernels by total GPU time
Result: benchmarks/results/profile-<label>.json, rendered by benchmarks/report.py.
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import statistics
import sys
import time
from collections import defaultdict

import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path[:0] = [os.path.join(ROOT, "src"), ROOT]

from envinfo import collect_environment, pick_device, sync  # noqa: E402
from model import GPT, GPTConfig  # noqa: E402
from static_decode import StaticDecoder  # noqa: E402

SIZES = {
    "tiny": dict(n_layer=4, n_head=4, n_embd=128, block_size=128),
    "small": dict(n_layer=6, n_head=6, n_embd=384, block_size=256),
    "medium": dict(n_layer=12, n_head=12, n_embd=768, block_size=512),
}
LAUNCH_PREFIXES = ("cudaLaunch", "cuLaunch", "cudaGraphLaunch", "cuGraphLaunch")


def summarize_events(events, steps: int, wall_ms_per_step: float, top: int = 6) -> dict:
    """Reduce profiler events to per-step numbers.

    ``events`` is an iterable of ``(name, is_device_op, duration_us)``. Kept free of torch types
    so the arithmetic is unit-testable without a GPU.
    """
    launches = aten = device_ops = 0
    busy_us = 0.0
    per_kernel = defaultdict(lambda: [0, 0.0])
    for name, is_device, dur_us in events:
        if is_device:
            device_ops += 1
            busy_us += dur_us
            per_kernel[name][0] += 1
            per_kernel[name][1] += dur_us
        elif name.startswith(LAUNCH_PREFIXES):
            launches += 1
        elif name.startswith("aten::"):
            aten += 1
    busy_ms = busy_us / 1000 / steps
    timed = device_ops > 0 and busy_us > 0  # a profiler version that hides durations must give n/a, not 100% idle
    kernels = sorted(per_kernel.items(), key=lambda kv: -kv[1][1])[:top]
    return {
        "wall_ms_per_step": wall_ms_per_step,
        # device ops without any host launch events means the profiler did not expose them: n/a, not zero
        "launches_per_step": launches / steps if launches or not device_ops else None,
        "device_ops_per_step": device_ops / steps,
        "gpu_busy_ms_per_step": busy_ms if timed else None,
        "gpu_idle_fraction": max(0.0, 1.0 - busy_ms / wall_ms_per_step) if timed and wall_ms_per_step else None,
        "aten_calls_per_step": aten / steps,
        "top_kernels": [{"name": n[:90], "calls_per_step": c / steps, "total_ms_per_step": t / 1000 / steps}
                        for n, (c, t) in kernels],
    }


def _device_time_us(e) -> float:
    for attr in ("device_time", "cuda_time"):  # renamed across PyTorch versions
        v = getattr(e, attr, None)
        if v is not None:
            return float(v)
    return 0.0


def profile_variant(fn, device: str, steps: int, trace_path: str | None) -> dict:
    from torch.profiler import ProfilerActivity, profile

    for _ in range(2):
        fn()
    sync(device)
    walls = []
    for _ in range(3):
        t = time.perf_counter()
        fn()
        sync(device)
        walls.append((time.perf_counter() - t) * 1000 / steps)
    acts = [ProfilerActivity.CPU] + ([ProfilerActivity.CUDA] if device.startswith("cuda") else [])
    with profile(activities=acts) as prof:
        fn()
        sync(device)
    if trace_path:
        os.makedirs(os.path.dirname(trace_path), exist_ok=True)
        prof.export_chrome_trace(trace_path)
    device_types = (torch.autograd.DeviceType.CUDA,) if device.startswith("cuda") else ()
    events = [(e.name, e.device_type in device_types, _device_time_us(e) if e.device_type in device_types else 0.0)
              for e in prof.events()]
    return summarize_events(events, steps, statistics.median(walls))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--device", default=None)
    p.add_argument("--size", default="small", choices=list(SIZES))
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--new", type=int, default=64, help="new tokens (prompt is 8)")
    p.add_argument("--label", default=None)
    p.add_argument("--trace", action="store_true", help="write Chrome/Perfetto traces under runs/<label>/profile/")
    p.add_argument("--out-dir", default=os.path.join(ROOT, "benchmarks", "results"))
    a = p.parse_args()

    device = pick_device(a.device)
    env = collect_environment(device)
    label = a.label or f"{socket.gethostname().split('.')[0].lower()}-{device.split(':')[0]}"
    torch.manual_seed(0)
    cfg = GPTConfig(vocab_size=96, dropout=0.0, **SIZES[a.size])
    model = GPT(cfg).to(device).eval()
    prompt = torch.randint(0, 96, (a.batch, 8), device=device)
    total = 8 + a.new
    if total > cfg.block_size:
        sys.exit(f"prompt 8 + --new {a.new} exceeds block_size {cfg.block_size} for size {a.size}")

    variants = {"dynamic KV cache": lambda: model.generate(prompt, a.new, temperature=0, use_cache=True)}
    eager = StaticDecoder(model, a.batch, max_len=total, use_graph=False)
    variants["static cache (eager)"] = lambda: eager.generate(prompt, a.new)
    graph_error = None
    if device.startswith("cuda"):
        try:
            graphed = StaticDecoder(model, a.batch, max_len=total, use_graph=True)
            variants["static cache + CUDA graph"] = lambda: graphed.generate(prompt, a.new)
        except Exception as exc:
            graph_error = f"{type(exc).__name__}: {exc}"

    out = {"label": label, "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "environment": env,
           "profile": {"size": a.size, "batch": a.batch, "prompt": 8, "new_tokens": a.new, "variants": {},
                       "graph_error": graph_error}}
    print(f"device={device} | {env.get('gpu_name') or env['platform']} | {a.size} batch={a.batch} new={a.new}")
    for name, fn in variants.items():
        trace = os.path.join(ROOT, "runs", label, "profile", f"{name.replace(' ', '_')}.json") if a.trace else None
        res = profile_variant(fn, device, a.new, trace)
        out["profile"]["variants"][name] = res
        idle = "n/a" if res["gpu_idle_fraction"] is None else f"{res['gpu_idle_fraction'] * 100:.0f}%"
        launches = "n/a" if res["launches_per_step"] is None else f"{res['launches_per_step']:.0f}"
        print(f"  {name:28s} wall {res['wall_ms_per_step']:.3f} ms/step | launches {launches}"
              f" | device ops {res['device_ops_per_step']:.0f} | aten {res['aten_calls_per_step']:.0f} | GPU idle {idle}")
    if graph_error:
        print(f"  CUDA graph variant unavailable: {graph_error}")
    os.makedirs(a.out_dir, exist_ok=True)
    path = os.path.join(a.out_dir, f"profile-{label}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
