"""Reproducible benchmark suite. Every number it prints is also written to JSON.

    python benchmarks/run_all.py                       # best available device, all suites
    python benchmarks/run_all.py --device cpu --quick
    python benchmarks/run_all.py --suites attention decode --label my-laptop
    python benchmarks/report.py                        # JSON -> benchmarks/RESULTS.md

Methodology (the previous scripts had none of this):
  * warmup iterations are discarded (kernel selection, allocator, lazy init, worker start-up)
  * the device is synchronised before and after every timed region (async CUDA / MPS)
  * each measurement is repeated; we report the median and the spread, not a single sample
  * every result file carries hardware, software versions and the git commit
  * suites that cannot run here (CUDA kernels, NCCL, FSDP memory) record *why* they were
    skipped instead of inventing numbers
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import socket
import statistics
import sys
import time

import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path[:0] = [os.path.join(ROOT, "src"), os.path.join(ROOT, "monitoring"), ROOT]

from dgpt_kernels import ops  # noqa: E402
from engine import make_grad_scaler, resolve_amp_dtype, train_step  # noqa: E402
from envinfo import collect_environment, pick_device, sync  # noqa: E402
from model import GPT, CausalSelfAttention, GPTConfig  # noqa: E402

SIZES = {
    "tiny": dict(n_layer=4, n_head=4, n_embd=128, block_size=128),
    "small": dict(n_layer=6, n_head=6, n_embd=384, block_size=256),
    "medium": dict(n_layer=12, n_head=12, n_embd=768, block_size=512),
}
PEAK_TFLOPS = {"A100": 312.0, "H100": 989.0, "T4": 65.0, "L4": 121.0}


# ----------------------------------------------------------------------------- harness
def bench(fn, device: str, warmup: int = 3, iters: int = 10, repeats: int = 5) -> dict:
    """Median/spread of ``fn()`` wall time in ms (device-synchronised, warmup discarded)."""
    for _ in range(warmup):
        fn()
    sync(device)
    samples = []
    for _ in range(repeats):
        t = time.perf_counter()
        for _ in range(iters):
            fn()
        sync(device)
        samples.append((time.perf_counter() - t) / iters * 1000)
    return {
        "median_ms": statistics.median(samples),
        "mean_ms": statistics.fmean(samples),
        "std_ms": statistics.pstdev(samples),
        "min_ms": min(samples),
        "repeats": repeats,
        "iters": iters,
    }


def table(title: str, columns: list[str], rows: list[list], note: str = "", **extra) -> dict:
    return {"status": "ok", "title": title, "columns": columns, "rows": rows, "note": note, **extra}


def skipped(title: str, reason: str) -> dict:
    return {"status": "skipped", "title": title, "reason": reason}


def fmt(x, digits=3):
    return round(x, digits) if isinstance(x, float) else x


# ----------------------------------------------------------------------------- suites
def suite_attention(device, quick):
    B, C, H = (4, 384, 6) if device == "cpu" else (8, 384, 6)
    rows = []
    for T in ([128, 256] if quick else [128, 256, 512]):
        cfg = dict(vocab_size=64, block_size=T, n_layer=1, n_head=H, n_embd=C, dropout=0.0)
        manual = CausalSelfAttention(GPTConfig(flash=False, **cfg)).to(device)
        fused = CausalSelfAttention(GPTConfig(flash=True, **cfg)).to(device)
        fused.load_state_dict(manual.state_dict())
        x = torch.randn(B, T, C, device=device, requires_grad=True)
        max_diff = (manual(x) - fused(x)).abs().max().item()  # same function, verified here too

        def step(m):
            return lambda: m(x).sum().backward()

        a = bench(step(manual), device, iters=5 if quick else 10)
        b = bench(step(fused), device, iters=5 if quick else 10)
        rows.append([T, fmt(a["median_ms"]), fmt(b["median_ms"]), fmt(a["median_ms"] / b["median_ms"], 2),
                     f"{max_diff:.1e}"])
    return table(f"Causal attention fwd+bwd (B={B}, C={C}, H={H})",
                 ["T", "manual ms", "SDPA ms", "speedup", "max |diff|"], rows,
                 "manual = explicit softmax(QK^T)V with a mask; SDPA = F.scaled_dot_product_attention.")


def suite_norm(device, quick):
    rows_n, dim = (2048, 1024) if device == "cpu" else (8192, 1024)
    x = torch.randn(rows_n, dim, device=device, requires_grad=True)
    w = torch.ones(dim, device=device, requires_grad=True)
    ln = torch.nn.LayerNorm(dim).to(device)
    cases = {
        "LayerNorm": lambda: ln(x),
        "RMSNorm (reference math)": lambda: ops.rmsnorm_reference(x, w),
        "RMSNorm (ops.rmsnorm: CUDA kernel if available)": lambda: ops.rmsnorm(x, w),
    }
    bytes_moved = 2 * rows_n * dim * 4  # read x + write y, fp32
    out = []
    for name, f in cases.items():
        fwd = bench(lambda f=f: f(), device, iters=10 if quick else 20)
        both = bench(lambda f=f: f().sum().backward(), device, iters=10 if quick else 20)
        out.append([name, fmt(fwd["median_ms"]), fmt(bytes_moved / (fwd["median_ms"] / 1000) / 1e9, 1),
                    fmt(both["median_ms"])])
    return table(f"Normalisation ({rows_n}x{dim}, fp32)", ["op", "fwd ms", "fwd GB/s", "fwd+bwd ms"], out,
                 "GB/s = (read+write bytes)/time; compare with the device's peak memory bandwidth.")


def suite_decode(device, quick):
    rows = []
    sizes = ["tiny"] if quick else ["tiny", "small"]
    for size in sizes:
        cfg = GPTConfig(vocab_size=96, dropout=0.0, **SIZES[size])
        model = GPT(cfg).to(device).eval()
        for batch, new in ([(1, 64)] if quick else [(1, 64), (1, 192), (8, 192)]):
            prompt = torch.randint(0, 96, (batch, 8), device=device)
            res = {}
            for cache in (True, False):
                r = bench(lambda cache=cache: model.generate(prompt, new, temperature=0, use_cache=cache),
                          device, warmup=1, iters=1, repeats=3)
                res[cache] = batch * new / (r["median_ms"] / 1000)
            same = torch.equal(model.generate(prompt, new, temperature=0, use_cache=True),
                               model.generate(prompt, new, temperature=0, use_cache=False))
            rows.append([size, batch, new, fmt(res[False], 0), fmt(res[True], 0), fmt(res[True] / res[False], 2),
                         "yes" if same else "NO"])
    return table("Autoregressive decoding (greedy)",
                 ["model", "batch", "new tokens", "no-cache tok/s", "KV-cache tok/s", "speedup", "identical output"],
                 rows, "Window is at most block_size; beyond it both paths re-encode the window.")


def suite_train(device, quick):
    env = collect_environment(device)
    peak = next((v for k, v in PEAK_TFLOPS.items() if k in env.get("gpu_name", "")), None)
    cuda = device.startswith("cuda")
    use_amp = cuda or device == "mps"
    # The dtype train.py would really use on this hardware (fp16 on GPUs without native bf16).
    amp_dtype, _ = resolve_amp_dtype(device.split(":")[0], torch.bfloat16)
    amp_dtype = amp_dtype or torch.bfloat16
    tag = "fp16" if amp_dtype == torch.float16 else "bf16"
    variants = [("manual attn + LayerNorm", dict(flash=False, norm="layernorm"), False),
                ("SDPA + LayerNorm", dict(flash=True, norm="layernorm"), False),
                ("SDPA + RMSNorm", dict(flash=True, norm="rmsnorm"), False)]
    if use_amp:
        variants += [(f"SDPA + LayerNorm + {tag}", dict(flash=True, norm="layernorm"), True),
                     (f"SDPA + RMSNorm + {tag}" + (" (CUDA kernel)" if cuda else ""),
                      dict(flash=True, norm="rmsnorm"), True)]
    rows = []
    for size in (["tiny"] if quick else (["tiny", "small"] if not cuda else ["small", "medium"])):
        B = 16 if device == "cpu" else 32
        for name, kw, amp in variants:
            model = opt = x = None
            try:
                if cuda:
                    torch.cuda.empty_cache()
                    torch.cuda.reset_peak_memory_stats()
                cfg = GPTConfig(vocab_size=96, dropout=0.0, **SIZES[size], **kw)
                torch.manual_seed(0)
                model = GPT(cfg).to(device)
                opt = model.configure_optimizer(3e-4, 0.1)
                x = torch.randint(0, 96, (B, cfg.block_size), device=device)
                scaler = make_grad_scaler(device.split(":")[0], amp, amp_dtype)
                r = bench(lambda: train_step(model, opt, [(x, x)], 1.0, device, amp=amp, amp_dtype=amp_dtype,
                                             scaler=scaler),
                          device, warmup=3, iters=3 if quick else 5, repeats=3)
                tps = B * cfg.block_size / (r["median_ms"] / 1000)
                mfu = tps * model.estimate_flops_per_token() / (peak * 1e12) if peak else None
                peak_gb = torch.cuda.max_memory_allocated() / 2**30 if cuda else None
                rows.append([size, name, fmt(r["median_ms"], 1), fmt(tps, 0), fmt(mfu, 3) if mfu else "n/a",
                             fmt(peak_gb, 2) if peak_gb is not None else "n/a"])
            except torch.OutOfMemoryError:
                # An OOM is a result (this variant does not fit at this size), not a reason to drop
                # every other row: the first T4 run lost the whole suite to one manual-attention OOM.
                rows.append([size, name, "OOM", "OOM", "n/a", "OOM"])
            finally:
                model = opt = x = None
                gc.collect()
                if cuda:
                    torch.cuda.empty_cache()
    return table(f"Training step throughput (batch {16 if device == 'cpu' else 32}, random tokens)",
                 ["model", "variant", "step ms", "tokens/s", "MFU", "peak GB"], rows,
                 "MFU only where the device's published peak is known (A100/H100/T4/L4). OOM = did not fit in "
                 "GPU memory. peak GB = torch.cuda.max_memory_allocated (CUDA only).")


def suite_data(device, quick):
    from torch.utils.data import DataLoader

    from dataset import TextDataset

    T, B = 128, 32
    ds = TextDataset(torch.randint(0, 96, (2_000_000,)), T)
    n = 50 if quick else 200
    rows = []
    for workers in ([0, 2] if quick else [0, 2, 4]):
        it = iter(DataLoader(ds, batch_size=B, shuffle=True, num_workers=workers, persistent_workers=workers > 0))
        for _ in range(5):  # warmup: worker start-up is not steady-state cost
            next(it)
        t = time.perf_counter()
        for _ in range(n):
            next(it)
        rows.append([f"DataLoader (workers={workers})", fmt(n / (time.perf_counter() - t), 0)])
    for _ in range(5):
        ds.batch(torch.randint(len(ds), (B,)))
    t = time.perf_counter()
    for _ in range(n):
        ds.batch(torch.randint(len(ds), (B,)))
    rows.append(["TextDataset.batch (vectorised, used by train.py)", fmt(n / (time.perf_counter() - t), 0)])
    return table(f"Batch assembly, {B}x{T} windows over a 2M-token corpus", ["pipeline", "batches/s"], rows,
                 "Worker start-up is excluded. The old benchmark timed start-up on a tiny in-memory tensor.")


def suite_precision(device, quick):
    cpu = device == "cpu"
    n = 512 if cpu else 4096  # low-precision matmul on CPU can be ~1000x slower: keep it bounded
    a = torch.randn(n, n, device=device)
    b = torch.randn(n, n, device=device)
    rows = []
    dtypes = [("fp32", None), ("bf16 autocast", torch.bfloat16)] + ([] if cpu else [("fp16 autocast", torch.float16)])
    for name, dtype in dtypes:
        try:
            def f():
                with torch.autocast(device_type=torch.device(device).type, dtype=dtype, enabled=dtype is not None):
                    return a @ b

            slow = cpu and dtype is not None
            r = bench(f, device, warmup=2 if slow else 5, iters=2 if slow else (5 if quick else 10),
                      repeats=3 if slow else 5)
            rows.append([name, fmt(r["median_ms"], 2), fmt(2 * n**3 / (r["median_ms"] / 1000) / 1e12, 3)])
        except Exception as exc:  # unsupported dtype on this backend: report it, do not hide it
            rows.append([name, "unsupported", str(exc)[:40]])
    return table(f"Matmul {n}x{n}", ["precision", "ms", "TFLOPS"], rows,
                 "On CPUs without a fast bf16 matmul path, autocast is far slower than fp32 - which is why "
                 "train.py enables AMP on CUDA only.")


def _scale_worker(rank, world, port, size, steps, repeats, out_path):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port), RANK=str(rank), WORLD_SIZE=str(world))
    import torch.distributed as dist

    cuda = torch.cuda.is_available()
    if cuda:
        torch.cuda.set_device(rank)
    dist.init_process_group("nccl" if cuda else "gloo", rank=rank, world_size=world)
    device = f"cuda:{rank}" if cuda else "cpu"
    from parallel import DistCtx, wrap_ddp

    cfg = GPTConfig(vocab_size=96, dropout=0.0, **SIZES[size])
    torch.manual_seed(0)
    model = wrap_ddp(GPT(cfg).to(device), DistCtx(rank, rank, world, device, "ddp"))
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    B = 8
    x = torch.randint(0, 96, (B, cfg.block_size), device=device)
    for _ in range(5):
        train_step(model, opt, [(x, x)], 1.0, device, amp=cuda)
    samples = []
    for _ in range(repeats):
        dist.barrier()
        sync(device)
        t = time.perf_counter()
        for _ in range(steps):
            train_step(model, opt, [(x, x)], 1.0, device, amp=cuda)
        sync(device)
        samples.append(B * cfg.block_size * world * steps / (time.perf_counter() - t))
    if rank == 0:
        with open(out_path, "w") as f:
            json.dump(samples, f)
    dist.destroy_process_group()


def suite_scaling(device, quick):
    import tempfile

    import torch.multiprocessing as mp

    cuda = torch.cuda.is_available()
    max_world = torch.cuda.device_count() if cuda else min(4, os.cpu_count() or 1)
    worlds = [w for w in (1, 2, 4, 8) if w <= max_world]
    if len(worlds) < 2:
        return skipped("DDP scaling", "needs at least 2 devices/processes")
    rows, base = [], None
    for w in worlds:
        with tempfile.TemporaryDirectory() as tmp, socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
            out = os.path.join(tmp, "r.json")
            s.close()
            mp.spawn(_scale_worker, args=(w, port, "tiny", 10 if quick else 20, 3, out), nprocs=w, join=True)
            samples = json.load(open(out))
        tps = statistics.median(samples)
        base = base or tps
        rows.append([w, fmt(tps, 0), fmt(statistics.pstdev(samples), 0), fmt(tps / (w * base), 3)])
    backend = "NCCL" if cuda else "Gloo on CPU"
    return table(f"DDP weak scaling ({backend}, tiny model, 8 sequences/rank)",
                 ["world", "tokens/s (median)", "std", "efficiency"], rows,
                 "efficiency = tokens/s / (world x single-rank tokens/s). "
                 + ("" if cuda else "CPU ranks share one chip's cores and memory bandwidth, so this "
                    "demonstrates the machinery, not GPU scaling."))


def _memory_worker(rank, world, port, strategy, size, out_path):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port), RANK=str(rank), WORLD_SIZE=str(world))
    import torch.distributed as dist

    cuda = torch.cuda.is_available()
    if cuda:
        torch.cuda.set_device(rank)
    dist.init_process_group("nccl" if cuda else "gloo", rank=rank, world_size=world)
    device = f"cuda:{rank}" if cuda else "cpu"
    from parallel import DistCtx, enable_activation_checkpointing, wrap_ddp, wrap_fsdp

    ctx = DistCtx(rank, rank, world, device, "fsdp" if strategy != "ddp" else "ddp")
    cfg = GPTConfig(vocab_size=96, dropout=0.0, **SIZES[size])
    torch.manual_seed(0)
    raw = GPT(cfg).to(device)
    if strategy == "fsdp+ac":
        enable_activation_checkpointing(raw)
    model = wrap_ddp(raw, ctx) if strategy == "ddp" else wrap_fsdp(raw, ctx, bf16=cuda)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    x = torch.randint(0, 96, (8, cfg.block_size), device=device)
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    for _ in range(3):
        train_step(model, opt, [(x, x)], 1.0, device, amp=cuda and strategy == "ddp")
    sync(device)
    if rank == 0:
        peak = torch.cuda.max_memory_allocated() / 2**20 if cuda else None
        json.dump({"peak_mb": peak}, open(out_path, "w"))
    dist.destroy_process_group()


def suite_memory(device, quick):
    import tempfile

    import torch.multiprocessing as mp

    if not torch.cuda.is_available() or torch.cuda.device_count() < 2:
        return skipped("Peak GPU memory: DDP vs FSDP vs FSDP+activation checkpointing",
                       "needs >= 2 CUDA GPUs (memory savings cannot be measured on CPU)")
    rows = []
    for size in ["small", "medium"]:
        for strategy in ["ddp", "fsdp", "fsdp+ac"]:
            with tempfile.TemporaryDirectory() as tmp, socket.socket() as s:
                s.bind(("127.0.0.1", 0))
                port = s.getsockname()[1]
                out = os.path.join(tmp, "r.json")
                s.close()
                world = torch.cuda.device_count()
                mp.spawn(_memory_worker, args=(world, port, strategy, size, out), nprocs=world, join=True)
                rows.append([size, strategy, world, fmt(json.load(open(out))["peak_mb"], 0)])
    return table("Peak GPU memory per rank (batch 8)", ["model", "strategy", "GPUs", "peak MB (rank 0)"], rows)


def suite_kernels(device, quick):
    if not torch.cuda.is_available():
        return skipped("Custom CUDA kernels vs PyTorch", "needs an NVIDIA GPU and the CUDA toolkit (nvcc)")
    if not ops.kernels_available():
        return {"status": "error", "title": "Custom CUDA kernels vs PyTorch",
                "reason": f"extension failed to build/load: {ops.load_error()!r}"}
    rows = []
    for rows_n, dim in [(4096, 1024), (16384, 1024), (4096, 4096)]:
        x = torch.randn(rows_n, dim, device="cuda")
        w = torch.rand(dim, device="cuda") + 0.5
        ref = ops.rmsnorm_reference(x, w)
        nbytes = 2 * rows_n * dim * 4
        impls = {
            "torch eager (reference)": lambda: ops.rmsnorm_reference(x, w),
            "CUDA naive (1 thread/row)": lambda: ops.rmsnorm(x, w, optimized=False),
            "CUDA optimized (block/row, smem reduce)": lambda: ops.rmsnorm(x, w, optimized=True),
        }
        try:
            compiled = torch.compile(ops.rmsnorm_reference)
            compiled(x, w)
            impls["torch.compile"] = lambda: compiled(x, w)
        except Exception:
            pass
        for name, f in impls.items():
            err = (f() - ref).abs().max().item()
            r = bench(f, "cuda", warmup=10, iters=50)
            rows.append([f"{rows_n}x{dim}", name, fmt(r["median_ms"], 4),
                         fmt(nbytes / (r["median_ms"] / 1000) / 1e9, 0), f"{err:.1e}"])
    a = torch.randn(1 << 24, device="cuda")
    b = torch.randn_like(a)
    for name, f in {"torch a+b": lambda: a + b, "CUDA vector_add": lambda: ops.vector_add(a, b)}.items():
        r = bench(f, "cuda", warmup=10, iters=50)
        rows.append(["16M floats", name, fmt(r["median_ms"], 4),
                     fmt(3 * a.numel() * 4 / (r["median_ms"] / 1000) / 1e9, 0), "0" if name == "torch a+b" else
                     f"{(ops.vector_add(a, b) - (a + b)).abs().max().item():.1e}"])
    return table("Custom CUDA kernels vs PyTorch", ["shape", "implementation", "ms", "GB/s", "max |err|"], rows,
                 "GB/s is effective bandwidth; compare with the GPU's peak (e.g. T4 320 GB/s).")


SUITES = {
    "attention": suite_attention, "norm": suite_norm, "decode": suite_decode, "train": suite_train,
    "data": suite_data, "precision": suite_precision, "scaling": suite_scaling, "memory": suite_memory,
    "kernels": suite_kernels,
}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--device", default=None)
    p.add_argument("--suites", nargs="+", default=list(SUITES), choices=list(SUITES))
    p.add_argument("--quick", action="store_true", help="smaller shapes / fewer iterations")
    p.add_argument("--label", default=None, help="result file name (default: <host>-<device>)")
    p.add_argument("--out-dir", default=os.path.join(ROOT, "benchmarks", "results"))
    a = p.parse_args()

    device = pick_device(a.device)
    env = collect_environment(device)
    label = a.label or f"{socket.gethostname().split('.')[0].lower()}-{device.split(':')[0]}"
    torch.manual_seed(0)
    result = {"label": label, "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "quick": a.quick,
              "environment": env, "suites": {}}
    print(f"device={device} | {env.get('gpu_name') or env['platform']} | torch {env['torch']}")
    for name in a.suites:
        t = time.perf_counter()
        try:
            res = SUITES[name](device, a.quick)
        except Exception as exc:  # one broken suite must not discard the others' numbers
            res = {"status": "error", "title": name, "reason": f"{type(exc).__name__}: {exc}"}
        res["seconds"] = round(time.perf_counter() - t, 1)
        result["suites"][name] = res
        print(f"\n== {res.get('title', name)} [{res['status']}, {res['seconds']}s]")
        if res["status"] == "ok":
            print("  " + " | ".join(res["columns"]))
            for row in res["rows"]:
                print("  " + " | ".join(str(c) for c in row))
        else:
            print("  " + res["reason"])
    os.makedirs(a.out_dir, exist_ok=True)
    path = os.path.join(a.out_dir, f"{label}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    print(f"\nwrote {path}")


if __name__ == "__main__":
    main()
