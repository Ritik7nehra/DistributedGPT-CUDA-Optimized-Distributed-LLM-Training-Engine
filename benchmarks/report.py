"""Render benchmarks/RESULTS.md from the JSON files in benchmarks/results/.

Nothing in RESULTS.md is typed by hand: it is a pure function of recorded runs, so it cannot
claim a number that was not measured.
"""

from __future__ import annotations

import glob
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
RESULTS = os.path.join(HERE, "results")
PEAK_GBPS = {"T4": 320.0}  # published memory bandwidth; only add a GPU once its datasheet value is checked


def md_table(columns, rows):
    esc = lambda c: str(c).replace("|", "\\|")  # noqa: E731  (a bare | inside a cell, e.g. "max |diff|", splits the column)
    out = ["| " + " | ".join(esc(c) for c in columns) + " |", "|" + "|".join("---" for _ in columns) + "|"]
    out += ["| " + " | ".join(esc(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def hw(env):
    """Human name of the compute device: GPU model, or CPU model (+ 'MPS GPU' for Apple GPUs)."""
    if env.get("gpu_name"):
        return env["gpu_name"]
    cpu = env.get("cpu_model") or env["platform"]
    return f"{cpu} (MPS GPU)" if env.get("device") == "mps" else cpu


def chip(env):
    """The machine itself (GPU model, else CPU model), without the device suffix ``hw`` adds for MPS."""
    return env.get("gpu_name") or env.get("cpu_model") or env["platform"]


def env_line(env):
    extra = f", {env['gpu_count']} GPU(s), CUDA {env.get('cuda')}, NCCL {env.get('nccl')}" if env.get("gpu_name") else ""
    commit = f", commit `{env.get('git_commit')}`" + (" (+local changes)" if env.get("git_dirty") else "")
    ram = f", {env['ram_gb']} GB RAM" if env.get("ram_gb") else ""
    return (f"{hw(env)}{extra} - {env['machine']}, {env['cpu_count']} logical CPUs{ram}, Python {env['python']}, "
            f"PyTorch {env['torch']}{commit}")


def load(pattern):
    return [json.load(open(p)) for p in sorted(glob.glob(os.path.join(RESULTS, pattern)))]


def amp_label(run):
    """Autocast dtype a recorded training run really used.

    Runs recorded before ``amp_dtype_used`` existed (the first T4 run) always autocast to the
    configured dtype on CUDA, so reading the config gives the truth rather than a guess.
    """
    if "amp_dtype_used" in run:
        return run["amp_dtype_used"] or "fp32"
    cfg = run.get("config", {}).get("train", {})
    if cfg.get("amp") and (run["environment"].get("device") or "").startswith(("cuda", "mps")):
        return {"bfloat16": "bf16", "float16": "fp16"}.get(cfg.get("amp_dtype"), cfg.get("amp_dtype"))
    return "fp32"


def kernel_summary(r):
    """Ranges over every recorded RMSNorm shape: kernel vs torch eager and vs torch.compile."""
    k = r["suites"].get("kernels")
    if not k or k["status"] != "ok":
        return None
    opt_name = "CUDA optimized (block/row, smem reduce)"
    by = {(x[0], x[1]): x for x in k["rows"]}
    shapes = [s for s in dict.fromkeys(x[0] for x in k["rows"]) if (s, opt_name) in by]
    if not shapes:
        return None
    vs_eager, vs_compile = [], []
    for s in shapes:
        o, e, c = by[(s, opt_name)], by.get((s, "torch eager (reference)")), by.get((s, "torch.compile"))
        if e:
            vs_eager.append(e[2] / o[2])
        if c:
            vs_compile.append(c[2] / o[2])
    gb = lambda impl: max((x[3] for x in k["rows"] if x[1] == impl and x[0] in shapes), default=None)  # noqa: E731
    peak = next((v for key, v in PEAK_GBPS.items() if key in r["environment"].get("gpu_name", "")), None)
    return {"shapes": shapes,
            "vs_eager": (min(vs_eager), max(vs_eager)) if vs_eager else None,
            "vs_compile": (min(vs_compile), max(vs_compile)) if vs_compile else None,
            "kernel_gbps": gb(opt_name), "eager_gbps": gb("torch eager (reference)"),
            "compile_gbps": gb("torch.compile"), "peak_gbps": peak,
            "max_err": max(float(by[(s, opt_name)][4]) for s in shapes)}


def build_evidence(perf, verif):
    """Small JSON for the web app: a pure function of the recorded results."""
    ev = {}
    name = lambda r: hw(r["environment"])  # noqa: E731
    # decode: the same fixed, non-cherry-picked row (small, batch 1, 192 tokens) for EVERY recorded
    # device, so the card shows where KV caching helps and where it does not (it does not on a T4).
    decode_rows = []
    for r in perf:
        d = r["suites"].get("decode")
        if d and d["status"] == "ok" and not r["environment"]["device"].startswith("mps"):
            rows = [x for x in d["rows"] if x[-1] == "yes"]
            row = next((x for x in rows if x[0] == "small" and x[1] == 1 and x[2] == 192), rows[-1] if rows else None)
            if row:
                decode_rows.append({"hardware": f"{name(r)} ({r['environment']['device']})", "model": row[0],
                                    "batch": row[1], "new_tokens": row[2], "no_cache_tps": row[3],
                                    "cache_tps": row[4], "speedup": row[5]})
    if decode_rows:
        ev["decode"] = dict(decode_rows[0], others=decode_rows[1:])
    for r in perf:  # custom CUDA kernel across every recorded rmsnorm shape
        ks = kernel_summary(r)
        if ks:
            ev["kernel"] = dict(ks, hardware=name(r))
            break
    if verif:
        v = verif[0]
        eq = v["equivalence"]
        ev["equivalence"] = {"hardware": name(v), "backend": eq[0]["backend"], "configs": len(eq),
                             "passed": sum(e["passed"] for e in eq), "max_diff": max(e["max_abs_param_diff"] for e in eq),
                             "max_world": max(e["world"] for e in eq)}
    cpu_ratio = None
    for r in perf:
        p = r["suites"].get("precision")
        if p and p["status"] == "ok" and r["environment"]["device"] == "cpu":
            ms = {row[0]: row[1] for row in p["rows"] if isinstance(row[1], (int, float))}
            if "fp32" in ms and "bf16 autocast" in ms:
                cpu_ratio = ms["bf16 autocast"] / ms["fp32"]
    for r in perf:
        t = r["suites"].get("train")
        if t and t["status"] == "ok" and r["environment"]["device"] != "cpu":
            tps = {(row[0], row[1]): row[3] for row in t["rows"] if isinstance(row[3], (int, float))}
            a = tps.get(("small", "SDPA + LayerNorm"))
            amp_name, b = next(((n, v) for (sz, n), v in tps.items()
                                if sz == "small" and n.startswith("SDPA + LayerNorm + ")), (None, None))
            if a and b:
                tag = amp_name.rsplit(" ", 1)[-1]
                text = f"small model, tokens/sec on {name(r)}."
                if cpu_ratio:
                    text += f" The same autocast on the CPU is {cpu_ratio:.0f}x slower, so AMP is enabled only on CUDA/MPS."
                ev["precision"] = {"headline": f"{b / a:.1f}×",
                                   "title": f"{tag} training speedup on " + ("the Apple GPU (MPS)" if r["environment"]["device"] == "mps" else "the GPU"),
                                   "text": text, "bars": [["fp32", a], [tag, b]]}
                break
    if "precision" not in ev and cpu_ratio:
        ev["precision"] = {"headline": f"{cpu_ratio:.0f}× slower", "title": "bf16 autocast on this CPU",
                           "text": "Low-precision matmul has no fast path here; AMP stays off on CPU.", "bars": None}
    return ev


def best_training_row(rows):
    """(fastest, fp32) 'SDPA + LayerNorm' rows of the largest model, i.e. what ``train.py`` would pick.

    The fp32 row is returned too so the headline can say how much mixed precision bought. The RMSNorm
    rows are left out on purpose: the recorded numbers show LayerNorm is the faster default.
    """
    cand = [x for x in rows if str(x[1]).startswith("SDPA + LayerNorm") and isinstance(x[3], (int, float))]
    if not cand:
        return None
    mine = [x for x in cand if x[0] == cand[-1][0]]  # rows are written smallest model first
    fp32 = next((x for x in mine if x[1] == "SDPA + LayerNorm"), mine[0])
    return max(mine, key=lambda x: x[3]), fp32


def build_headline(perf, verif, studies, runs=()):
    """The short results table embedded in README.md (all values looked up, none typed)."""
    name = lambda r: hw(r["environment"])  # noqa: E731
    rows = []
    for v in verif:  # one pair of rows per recorded machine: the failures of one must not hide behind the passes of another
        pt, eq = v["pytest"], v["equivalence"]
        failed = f"**{pt['failed']} failed**" if pt["failed"] else "0 failed"
        where = f"commit `{v['environment'].get('git_commit')}`" + (", local changes" if v["environment"].get("git_dirty") else "")
        detail = " - listed in [`benchmarks/RESULTS.md`](benchmarks/RESULTS.md)" if pt["failed"] else ""
        rows.append([f"Test suite ({chip(v['environment'])})", f"**{pt['passed']} passed**, {failed}, {pt['skipped']} skipped "
                                                f"(skipped = tests that need hardware this machine lacks; {where}){detail}"])
        rows.append([f"DDP / FSDP2 = single process ({chip(v['environment'])})",
                     f"max parameter difference **{max(e['max_abs_param_diff'] for e in eq):.1e}** over {len(eq)} "
                     f"configurations (up to {max(e['world'] for e in eq)} ranks, with gradient accumulation; {eq[0]['backend']})"])
    for st in studies:
        s_ = st["study"]
        base = s_["variants"].get("baseline (LayerNorm, SDPA attention)")
        if base:
            b = s_["baselines"]
            rows.append(["Language-model quality", f"val loss **{base['mean']:.3f} +- {base['std']:.3f}** nats/char "
                         f"({base['bits_per_char_mean']:.2f} bits/char, {len(s_['seeds'])} seeds, {s_['steps']} steps) vs "
                         f"unigram {b['unigram_nats']:.2f} and bigram {b['bigram_nats']:.2f} ({name(st)})"])
        break
    for r in perf:  # decode speedup per device: it is a CPU win and, on a small GPU, mostly not
        dec = r["suites"].get("decode")
        if dec and dec["status"] == "ok" and r["environment"]["device"] in ("cpu", "cuda"):
            ok = [x for x in dec["rows"] if x[-1] == "yes"]
            lo, hi = min(x[5] for x in ok), max(x[5] for x in ok)
            kind = "CPU" if r["environment"]["device"] == "cpu" else "GPU"
            note = "" if lo >= 1 else " - **slower than recomputing in some configurations** (see the decode table in RESULTS.md)"
            rows.append([f"KV-cache decoding ({kind})", f"**{lo:.2f}x - {hi:.1f}x** vs recomputing, output identical in "
                                                        f"{len(ok)}/{len(dec['rows'])} configurations ({name(r)}){note}"])
    for r in perf:
        att = r["suites"].get("attention")
        if att and att["status"] == "ok":
            last = att["rows"][-1]
            rows.append([f"SDPA attention ({r['environment']['device']})", f"{last[3]}x vs explicit softmax at T={last[0]}; "
                                                                            f"max |diff| {last[4]} ({name(r)})"])
    for r in perf:
        t = r["suites"].get("train")
        if t and t["status"] == "ok":
            best = best_training_row(t["rows"])
            if best:
                big, fp32 = best
                amp = big[1][len("SDPA + LayerNorm"):].strip(" +") or "fp32"
                text = f"{big[3]:,.0f} tokens/s ({big[0]} model, {amp}, {name(r)})"
                if fp32 is not big:
                    text += f"; {big[3] / fp32[3]:.1f}x the fp32 run of the same model ({fp32[3]:,.0f} tokens/s)"
                rows.append([f"Training throughput ({r['environment']['device']})", text])
        p = r["suites"].get("precision")
        if p and p["status"] == "ok":
            ms = {x[0]: x[1] for x in p["rows"] if isinstance(x[1], (int, float))}
            if "fp32" in ms and "bf16 autocast" in ms:
                ratio = ms["fp32"] / ms["bf16 autocast"]
                dev = r["environment"]["device"]
                if ratio >= 1:
                    text = f"{ratio:.1f}x faster than fp32"
                elif dev == "cuda":
                    text = f"{1 / ratio:.1f}x **slower** than fp32 (this GPU has no native bf16)"
                    if "fp16 autocast" in ms:
                        text += f"; fp16 autocast is {ms['fp32'] / ms['fp16 autocast']:.1f}x faster, which train.py now selects"
                else:
                    text = f"{1 / ratio:.0f}x **slower** (so AMP is off on CPU)"
                rows.append([f"bf16 autocast matmul ({dev})", f"{text} ({name(r)})"])
    for r in perf:
        ks = kernel_summary(r)
        if ks:
            text = (f"**{ks['vs_eager'][0]:.1f}x - {ks['vs_eager'][1]:.1f}x** faster than PyTorch eager across "
                    f"{len(ks['shapes'])} shapes (best {ks['kernel_gbps']:.0f} GB/s"
                    + (f" = {100 * ks['kernel_gbps'] / ks['peak_gbps']:.0f}% of the {ks['peak_gbps']:.0f} GB/s peak"
                       if ks["peak_gbps"] else "")
                    + f", fp32, max |err| {ks['max_err']:.0e}, {name(r)})")
            if ks["vs_compile"]:
                text += (f"; **{ks['vs_compile'][0]:.2f}x - {ks['vs_compile'][1]:.2f}x** vs `torch.compile` "
                         f"(>1 = kernel faster)")
            rows.append(["Custom CUDA RMSNorm kernel", text + "; forward pass only"])
    for run in runs:
        env = run["environment"]
        if run.get("tokens_per_sec"):
            mfu = f", MFU {run['mfu'] * 100:.1f}%" if run.get("mfu") else ""
            rows.append([f"Single-GPU training run ({env.get('device')})",
                         f"{run['tokens_per_sec']:,.0f} tokens/s{mfu}, {run['params'] / 1e6:.1f}M params, {run['steps']} steps, "
                         f"val loss {run['final_val_loss']:.3f} ({amp_label(run)} autocast, "
                         f"{name({'environment': env})})"])
    machines = {}  # one entry per physical machine: its devices, PyTorch version and every commit it was measured at
    for r in list(verif) + list(perf) + list(runs):
        e = r["environment"]
        m = machines.setdefault(chip(e), {"devices": [], "torch": [], "commits": []})
        for key, val in (("devices", e.get("device")), ("torch", e.get("torch")), ("commits", e.get("git_commit"))):
            if val and val not in m[key]:
                m[key].append(val)
    head = ("Recorded on: " + "; ".join(
        f"**{c}** ({'/'.join(m['devices'])}; PyTorch {'/'.join(m['torch'])}; commit "
        + ", ".join(f"`{x}`" for x in m["commits"]) + ")" for c, m in machines.items()) +
        ". Each row names the hardware it was measured on; full tables are in "
        "[`benchmarks/RESULTS.md`](benchmarks/RESULTS.md).") if machines else ""
    return head + "\n\n" + md_table(["Area", "Result"], rows) if rows else ""


def short(text, n=240):
    text = " ".join(str(text).split())
    return text if len(text) <= n else text[:n].rstrip() + " ..."


def suite_md(res, truncate=False):
    """One benchmark suite as markdown; failed/skipped suites say so instead of vanishing."""
    if res["status"] == "ok":
        out = [f"**{res['title']}**", "", md_table(res["columns"], res["rows"]), ""]
        if res.get("note"):
            out += [f"_{res['note']}_", ""]
        return out
    reason = short(res["reason"]) if truncate else res["reason"]
    return [f"**{res['title']}** - _{res['status']}: {reason}_", ""]


def study_md(s):
    st = s["study"]
    b = st["baselines"]
    rows = [[n, f"{v['mean']:.4f} +- {v['std']:.4f}", f"{v['bits_per_char_mean']:.3f}",
             ", ".join(f"{x:.3f}" for x in v["val_loss"])] for n, v in st["variants"].items()]
    return [f"**{s['label']}** - {env_line(s['environment'])}", "",
            f"{st['steps']} steps of `{st['config']}` on `{st['device']}`, seeds {st['seeds']}, corpus "
            f"{st['corpus_chars']:,} chars (sha256 `{st['corpus_sha256'][:16]}...`).", "",
            f"Reference points (nats/char): uniform {b['uniform_nats']:.3f}, unigram {b['unigram_nats']:.3f}, "
            f"bigram {b['bigram_nats']:.3f}.", "",
            md_table(["variant", "val loss (nats) mean +- std", "bits/char", "per-seed"], rows), ""]


def run_md(run):
    env = run["environment"]
    note = f" Note: {run['precision_note']}." if run.get("precision_note") else ""
    mfu = f"{run['mfu'] * 100:.1f}%" if run.get("mfu") else "n/a"
    mem = f"{run['peak_gpu_mem_mb']:,.0f} MB" if run.get("peak_gpu_mem_mb") else "n/a"
    return [f"**{run['strategy']} x{run['world_size']}** - {env_line(env)}", "",
            md_table(["params", "steps", "tokens/step", "autocast", "tokens/s", "MFU", "peak GPU mem",
                      "final val loss", "bits/char"],
                     [[f"{run['params']:,}", run["steps"], f"{run['tokens_per_step']:,}", amp_label(run),
                       f"{run['tokens_per_sec']:,.0f}" if run.get("tokens_per_sec") else "n/a", mfu, mem,
                       f"{run['final_val_loss']:.4f}", f"{run['val_bits_per_char']:.3f}"]]), "",
            f"_Corpus sha256 `{run['corpus']['sha256'][:16]}...`; MFU uses the GPU's published peak "
            f"({'fp16 tensor-core' if env.get('gpu_name') else 'n/a'}).{note}_", ""]


PROMPT_LEN = 8  # run_all.suite_decode starts every generation from an 8-token prompt


def decode_roofline_md(r):
    """Recorded decode rows against the device's bandwidth floor (empty if no datasheet spec / no data)."""
    sys.path[:0] = [os.path.join(ROOT, "src"), ROOT]
    from benchmarks import run_all  # model sizes live next to the benchmarks that use them
    from model import GPTConfig
    from roofline import decode_step_cost, find_spec, step_floor

    spec = find_spec(r["environment"].get("gpu_name"))
    dec = r["suites"].get("decode")
    if spec is None or not dec or dec["status"] != "ok":
        return []
    rows, measured, floors, intens, ridge = [], [], [], [], None
    for size, batch, new, _nocache, kv_tps, *_ in dec["rows"]:
        cfg = GPTConfig(vocab_size=96, dropout=0.0, **run_all.SIZES[size])
        step_ms = 1000.0 * batch / float(kv_tps)
        if PROMPT_LEN + new > cfg.block_size:
            rows.append([size, batch, new, f"{step_ms:.3g}", "n/a", "n/a", "n/a",
                         f"{PROMPT_LEN}+{new} tokens > block_size {cfg.block_size}: re-encodes the window each step"])
            continue
        f = step_floor(decode_step_cost(cfg, batch, ctx=PROMPT_LEN + new // 2), spec)
        measured.append(step_ms), floors.append(f["floor_ms"]), intens.append(f["intensity"])
        ridge = f["ridge"]
        rows.append([size, batch, new, f"{step_ms:.3g}", f"{f['floor_ms']:.3g}", f["bound"],
                     f"{f['floor_ms'] / step_ms * 100:.1f}%", "pure decode"])
    if not measured:
        return []
    span = (f"Across the pure-decode rows the measured step time varies {max(measured) / min(measured):.1f}x while the "
            f"bandwidth floor varies {max(floors) / min(floors):.0f}x. Arithmetic intensity is {min(intens):.1f}-"
            f"{max(intens):.1f} FLOPs/byte against a ridge point of {ridge:.0f}, so every step is memory-bound "
            f"and the floor is bytes/bandwidth.")
    return ["**Decode vs the bandwidth floor** (recorded KV-cache decode rows; floor from `src/roofline.py`, "
            f"{spec.name} datasheet peaks)", "",
            md_table(["model", "batch", "new tokens", "measured ms/step", "floor ms/step", "bound",
                      "floor as % of measured", "regime"], rows), "", f"_{span}_", ""]


def profile_md(p):
    pr = p["profile"]
    f = lambda x, d=2: "n/a" if x is None else f"{x:.{d}f}"  # noqa: E731
    rows = [[name, f(v["wall_ms_per_step"], 3), f(v["launches_per_step"], 0), f(v["device_ops_per_step"], 0),
             f(v["aten_calls_per_step"], 0), f(v["gpu_busy_ms_per_step"], 3),
             "n/a" if v["gpu_idle_fraction"] is None else f"{v['gpu_idle_fraction'] * 100:.0f}%"]
            for name, v in pr["variants"].items()]
    out = [f"**Decode step profile** - `{pr['size']}` model, batch {pr['batch']}, {pr['new_tokens']} new tokens "
           f"(`scripts/profile_decode.py`)", "",
           md_table(["variant", "wall ms/step", "host launches/step", "device ops/step", "aten calls/step (nested)",
                     "GPU busy ms/step", "GPU idle"], rows), ""]
    if pr.get("graph_error"):
        out += [f"_CUDA-graph variant unavailable: {short(pr['graph_error'])}_", ""]
    return out


def build_cuda_section(perf, verif, studies, runs, profiles=()):
    """Every recorded NVIDIA-GPU result, in full, for the README (a pure function of the JSON)."""
    gpus = [r for r in perf if (r["environment"].get("device") or "").startswith("cuda")]
    if not gpus:
        return ("_No NVIDIA GPU result is recorded yet. Run `bash scripts/gpu_verify.sh` or the Colab notebook "
                "(see `docs/GPU_VERIFICATION.md`)._")
    L = ["Generated by `python benchmarks/report.py` from `benchmarks/results/*.json`: every number was measured "
         "by the scripts in this repository on the hardware named, and anything that failed or was skipped is "
         "listed as such.", ""]
    for r in gpus:
        env = r["environment"]
        L += [f"### {hw(env)} ({env.get('gpu_count', 1)} GPU, {env.get('gpu_mem_gb', '?')} GB)", "", env_line(env), ""]
        for res in r["suites"].values():
            L += suite_md(res, truncate=True)
        L += decode_roofline_md(r)
        if "decode_overhead" not in r["suites"]:
            L += ["_Static-cache / CUDA-graph decoding is not measured on this GPU yet "
                  "(`python benchmarks/run_all.py --suites decode_overhead`)._", ""]
        mine = [p for p in profiles if p["environment"].get("gpu_name") == env.get("gpu_name")]
        for p in mine:
            L += profile_md(p)
        if not mine:
            L += ["_No kernel-launch profile of a decode step is recorded for this GPU yet "
                  "(`python scripts/profile_decode.py`)._", ""]
        for s in studies:
            if s["label"] == r["label"]:
                L += ["**Training study** (same model, several seeds)", ""] + study_md(s)
        for run in runs:
            if run["environment"].get("gpu_name") == env.get("gpu_name"):
                L += ["**Full training run**", ""] + run_md(run)
        if not any(v["label"] == r["label"] for v in verif):
            L += ["_Correctness on this GPU (pytest including the GPU-only tests, DDP/FSDP2 equivalence) is not "
                  "recorded yet._", ""]
    return "\n".join(L).rstrip()


SERVING_KEYS = ("policies", "load_sweep", "paging", "prefix", "cluster")


def serving_md(r):
    """One recorded serving benchmark (benchmarks/serving_bench.py) as markdown."""
    sv = r["serving"]
    m = sv["model"]
    out = [f"**{r['label']}** - {env_line(r['environment'])}" + (" - quick mode" if r.get("quick") else ""), "",
           f"Model: {m['n_layer']} layers, width {m['n_embd']}, {m['n_head']} heads, context {m['block_size']} tokens, "
           f"random weights (throughput and latency do not depend on the weights). A server that handles one "
           f"request at a time sustains {sv['calibration']['sequential_capacity_req_s']:.1f} requests/s on this "
           f"machine for the default request shape; offered loads below are multiples of that.", ""]
    for key in SERVING_KEYS:
        if key in sv:
            out += suite_md(sv[key])
    return out


def build_serving_section(serving):
    """README block for the serving engine: a pure function of benchmarks/results/serving-*.json."""
    if not serving:
        return ("_No serving benchmark is recorded yet. Run `python benchmarks/serving_bench.py` "
                "then `python benchmarks/report.py`._")
    L = ["Generated by `python benchmarks/report.py` from `benchmarks/results/serving-*.json`. Requests arrive "
         "as a Poisson process with heavy-tailed prompt and output lengths; the real model runs on the device "
         "named, and each iteration's measured time advances a virtual clock, so latencies are real compute "
         "plus queueing. Replicas are simulated as parallel devices.", ""]
    for r in serving:
        L += serving_md(r)
    L += ["_Not measured here: vLLM, Hugging Face `generate`, or any CUDA GPU. They need their own installs and "
          "a GPU, and this repository's model is a small from-scratch GPT rather than a checkpoint they can load. "
          "Run `python benchmarks/serving_bench.py` on a GPU to record that hardware's rows next to these._"]
    return "\n".join(L).rstrip()


PERF_KEYS = ("comm_fit", "comm_holdout", "step_time", "ordering", "memory")
FT_KEYS = ("recovery", "interval", "straggler")


def perfmodel_md(r):
    """One recorded performance-model run (benchmarks/perfmodel_bench.py) as markdown."""
    pm = r["perfmodel"]
    out = [f"**{r['label']}** - {env_line(r['environment'])}" + (" - quick mode" if r.get("quick") else ""), ""]
    for key in PERF_KEYS:
        if key in pm:
            out += suite_md(pm[key])
    return out


def has_nccl(perfmodel):
    return any("NCCL" in str(row) for r in perfmodel for row in r["perfmodel"].get("comm_fit", {}).get("rows", []))


def build_perfmodel_section(perfmodel):
    if not perfmodel:
        return ("_No performance-model run is recorded yet. Run `python benchmarks/perfmodel_bench.py` "
                "then `python benchmarks/report.py`._")
    L = ["Generated by `python benchmarks/report.py` from `benchmarks/results/perfmodel-*.json`. Inputs to the model "
         "(collective timings, single-process step time) are measured; its outputs are never adjusted to match the "
         "runs they are compared with, and each row says where the measurement landed and how far it missed.", ""]
    for r in perfmodel:
        L += perfmodel_md(r)
    if not has_nccl(perfmodel):
        L += ["_Not measured here: NCCL on GPUs. Everything above ran with Gloo on CPU processes that share one chip, "
              "so communication and compute compete for the same cores. The memory-peak column has no measured side "
              "without a CUDA allocator. Run `python benchmarks/perfmodel_bench.py` on a machine with 2+ GPUs "
              "(or `bash scripts/gpu_verify.sh` there) to record those rows._"]
    return "\n".join(L).rstrip()


def ft_md(r):
    """One recorded fault-tolerance run (benchmarks/ft_bench.py) as markdown."""
    ft = r["faulttol"]
    job = ft["job"]
    m = job["model"]
    out = [f"**{r['label']}** - {env_line(r['environment'])}" + (" - quick mode" if r.get("quick") else ""), "",
           f"Job: {job['world']}-rank DDP, {job['steps']} steps, a {m['n_layer']}-layer / width-{m['n_embd']} GPT on a synthetic "
           f"corpus (loss {job['loss_first']:.3f} to {job['loss_last']:.3f}), checkpoint every {job['checkpoint_every']} steps "
           f"(a write takes {job['checkpoint_write_ms']:.1f} ms). Uninterrupted wall time {job['baseline_wall_s']:.1f} s.", ""]
    for key in FT_KEYS:
        if key in ft:
            out += suite_md(ft[key])
    return out


def build_ft_section(ft):
    if not ft:
        return ("_No fault-tolerance run is recorded yet. Run `python benchmarks/ft_bench.py` "
                "then `python benchmarks/report.py`._")
    L = ["Generated by `python benchmarks/report.py` from `benchmarks/results/ft-*.json`. Every failure below was injected "
         "into a real multi-process training job and recovered by the supervisor; the numbers are measured, not simulated.", ""]
    for r in ft:
        L += ft_md(r)
    if not any((r["environment"].get("device") or "").startswith("cuda") for r in ft):
        L += ["_Not measured here: GPU/NCCL jobs (a hung NCCL collective is detected by NCCL's own watchdog and timeout "
              "settings, which differ from the Gloo timeout used above). Run `python benchmarks/ft_bench.py` on a machine "
              "with 2+ GPUs to record them._"]
    return "\n".join(L).rstrip()


RL_KEYS = ("learning", "sync_async", "straggler", "dispatch", "batching", "weightsync", "ddp")


def rl_md(r):
    """One recorded RL-loop study (benchmarks/rl_bench.py) as markdown."""
    rl = r["rl"]
    st = rl["setup"]
    out = [f"**{r['label']}** - {env_line(r['environment'])}" + (" - quick mode" if r.get("quick") else ""), "",
           f"Setup: {st['workers']} rollout worker processes (1 thread each) + 1 learner; {st['prompts_per_update']} prompts x "
           f"{st['group_size']} samples per update; timing rows are the median of {st['repeats']} repeat(s).", ""]
    for key in RL_KEYS:
        if key in rl:
            out += suite_md(rl[key])
    return out


def build_rl_section(rl):
    if not rl:
        return ("_No RL-loop study is recorded yet. Run `python benchmarks/rl_bench.py` "
                "then `python benchmarks/report.py`._")
    L = ["Generated by `python benchmarks/report.py` from `benchmarks/results/rl-*.json`. All rows are real processes: rollouts from "
         "the continuous-batching engine, a PPO-style learner, weights moved through shared memory.", ""]
    for r in rl:
        L += rl_md(r)
    L += ["_Not measured here: GPU rollout or learner utilization, NCCL or network weight broadcast, a learner sharded with FSDP, "
          "and an LLM-scale model. Utilization above is CPU-busy time of small processes sharing one chip; the structure of the "
          "effects (idle time from synchronisation, tail rollouts, staleness) is what transfers, not the absolute levels._"]
    return "\n".join(L).rstrip()


def replace_block(text, start, end, body):
    if start in text and end in text:
        return text[: text.index(start) + len(start)] + "\n" + body + "\n" + text[text.index(end):]
    return text


def main() -> None:
    verif, studies, perf = load("verification-*.json"), load("study-*.json"), load("*.json")
    runs = load("train-*.json")  # summary.json of full src/train.py runs
    profiles = load("profile-*.json")  # scripts/profile_decode.py
    serving = load("serving-*.json")  # benchmarks/serving_bench.py
    perfmodel = load("perfmodel-*.json")  # benchmarks/perfmodel_bench.py
    faulttol = load("ft-*.json")  # benchmarks/ft_bench.py
    rlruns = load("rl-*.json")  # benchmarks/rl_bench.py
    perf = [r for r in perf if "suites" in r]
    has_cuda = any((r["environment"].get("device") or "").startswith("cuda") and r["environment"].get("gpu_name")
                   for r in perf)

    L = ["# Results", "",
         "Generated by `python benchmarks/report.py` from `benchmarks/results/*.json`. Every number below was "
         "produced by the scripts in this repository on the hardware listed with it; nothing is estimated.", ""]
    if not has_cuda:
        L += ["> **No NVIDIA GPU result is recorded yet.** CUDA-kernel, NCCL-scaling and FSDP-memory rows are "
              "reported as *skipped* until `scripts/gpu_verify.sh` has been run on a GPU machine "
              "(see `docs/GPU_VERIFICATION.md`).", ""]

    L += ["## 1. Correctness", ""]
    for v in verif:
        L += [f"**{v['label']}** - {env_line(v['environment'])}", "",
              f"- pytest: **{v['pytest']['passed']} passed**, {v['pytest']['failed']} failed, "
              f"{v['pytest']['skipped']} skipped ({v['pytest']['seconds']} s)  ", ""]
        if v["pytest"]["failed"] or v["pytest"].get("errors"):
            names = v["pytest"].get("failed_tests")
            if names:
                L += ["Failed tests:", ""] + [f"- `{f['test']}`" + (f" - {f['message']}" if f["message"] else "") for f in names] + [""]
            else:
                L += ["_Which tests failed was not recorded by this run (`scripts/verify_all.py` now records the test ids)._", ""]
        rows = [[e["strategy"].upper(), e["world"], e["accum"], e["backend"], f"{e['max_abs_param_diff']:.1e}",
                 ("PASS" if e["passed"] else "FAIL") + (" (a rank aborted in teardown after the comparison)"
                                                if e.get("teardown_abort") else "")] for e in v["equivalence"]]
        L += ["Distributed training vs a single process on identical global batches (4 SGD steps, every "
              "parameter compared; tolerance 1e-5):", "",
              md_table(["strategy", "ranks", "grad-accum", "backend", "max abs param diff", "result"], rows), ""]
    if not verif:
        L += ["_Run `python scripts/verify_all.py`._", ""]

    L += ["## 2. Training study", ""]
    for s in studies:
        L += study_md(s)
    if not studies:
        L += ["_Run `python scripts/run_study.py`._", ""]

    L += ["## 3. Performance", ""]
    for r in perf:
        L += [f"### {r['label']}", "", env_line(r["environment"]) + (" - quick mode" if r.get("quick") else ""), ""]
        for res in r["suites"].values():
            L += suite_md(res)
        L += decode_roofline_md(r)
    if not perf:
        L += ["_Run `python benchmarks/run_all.py`._", ""]

    L += ["## 4. Full training runs", ""]
    for run in runs:
        L += run_md(run)
    if not runs:
        L += ["_Run `python src/train.py ...` and copy its `summary.json` to `benchmarks/results/train-<label>.json`._", ""]

    L += ["## 5. Decode profiles", ""]
    for p in profiles:
        L += [f"### {p['label']}", "", env_line(p["environment"]), ""] + profile_md(p)
    if not profiles:
        L += ["_Run `python scripts/profile_decode.py`._", ""]

    L += ["## 6. Serving", ""]
    for r in serving:
        L += [f"### {r['label']}", ""] + serving_md(r)
    if not serving:
        L += ["_Run `python benchmarks/serving_bench.py`._", ""]

    L += ["## 7. Distributed performance model", ""]
    for r in perfmodel:
        L += [f"### {r['label']}", ""] + perfmodel_md(r)
    if not perfmodel:
        L += ["_Run `python benchmarks/perfmodel_bench.py`._", ""]

    L += ["## 8. Fault tolerance", ""]
    for r in faulttol:
        L += [f"### {r['label']}", ""] + ft_md(r)
    if not faulttol:
        L += ["_Run `python benchmarks/ft_bench.py`._", ""]

    L += ["## 9. RL post-training loop", ""]
    for r in rlruns:
        L += [f"### {r['label']}", ""] + rl_md(r)
    if not rlruns:
        L += ["_Run `python benchmarks/rl_bench.py`._", ""]

    evidence = build_evidence(perf, verif)
    with open(os.path.join(HERE, "..", "webapp", "evidence.json"), "w", encoding="utf-8") as f:
        json.dump(evidence, f, indent=2)

    readme = os.path.join(HERE, "..", "README.md")
    text = open(readme, encoding="utf-8").read()
    text = replace_block(text, "<!-- RESULTS:START -->", "<!-- RESULTS:END -->",
                         build_headline(perf, verif, studies, runs))
    text = replace_block(text, "<!-- CUDA:START -->", "<!-- CUDA:END -->",
                         build_cuda_section(perf, verif, studies, runs, profiles))
    text = replace_block(text, "<!-- SERVING:START -->", "<!-- SERVING:END -->", build_serving_section(serving))
    text = replace_block(text, "<!-- PERFMODEL:START -->", "<!-- PERFMODEL:END -->", build_perfmodel_section(perfmodel))
    text = replace_block(text, "<!-- FT:START -->", "<!-- FT:END -->", build_ft_section(faulttol))
    text = replace_block(text, "<!-- RL:START -->", "<!-- RL:END -->", build_rl_section(rlruns))
    open(readme, "w", encoding="utf-8").write(text)

    path = os.path.join(HERE, "RESULTS.md")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(L).rstrip() + "\n")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
