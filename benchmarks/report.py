"""Render benchmarks/RESULTS.md from the JSON files in benchmarks/results/.

Nothing in RESULTS.md is typed by hand: it is a pure function of recorded runs, so it cannot
claim a number that was not measured.
"""

from __future__ import annotations

import glob
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")


def md_table(columns, rows):
    out = ["| " + " | ".join(str(c) for c in columns) + " |", "|" + "|".join("---" for _ in columns) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def hw(env):
    """Human name of the compute device: GPU model, or CPU model (+ 'MPS GPU' for Apple GPUs)."""
    if env.get("gpu_name"):
        return env["gpu_name"]
    cpu = env.get("cpu_model") or env["platform"]
    return f"{cpu} (MPS GPU)" if env.get("device") == "mps" else cpu


def env_line(env):
    extra = f", {env['gpu_count']} GPU(s), CUDA {env.get('cuda')}, NCCL {env.get('nccl')}" if env.get("gpu_name") else ""
    commit = f", commit `{env.get('git_commit')}`" + (" (+local changes)" if env.get("git_dirty") else "")
    ram = f", {env['ram_gb']} GB RAM" if env.get("ram_gb") else ""
    return (f"{hw(env)}{extra} - {env['machine']}, {env['cpu_count']} logical CPUs{ram}, Python {env['python']}, "
            f"PyTorch {env['torch']}{commit}")


def load(pattern):
    return [json.load(open(p)) for p in sorted(glob.glob(os.path.join(RESULTS, pattern)))]


def build_evidence(perf, verif):
    """Small JSON for the web app: a pure function of the recorded results."""
    ev = {}
    name = lambda r: hw(r["environment"])  # noqa: E731
    for r in perf:  # decode: fixed, non-cherry-picked representative row (small, batch 1, 192 tokens)
        d = r["suites"].get("decode")
        if d and d["status"] == "ok" and not r["environment"]["device"].startswith("mps"):
            rows = [x for x in d["rows"] if x[-1] == "yes"]
            row = next((x for x in rows if x[0] == "small" and x[1] == 1 and x[2] == 192), rows[-1] if rows else None)
            if row:
                ev["decode"] = {"hardware": f"{name(r)} ({r['environment']['device']})", "model": row[0], "batch": row[1],
                                "new_tokens": row[2], "no_cache_tps": row[3], "cache_tps": row[4], "speedup": row[5]}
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
            tps = {(row[0], row[1]): row[3] for row in t["rows"]}
            a, b = tps.get(("small", "SDPA + LayerNorm")), tps.get(("small", "SDPA + LayerNorm + bf16"))
            if a and b:
                text = f"small model, tokens/sec on {name(r)}."
                if cpu_ratio:
                    text += f" The same autocast on the CPU is {cpu_ratio:.0f}x slower, so AMP is enabled only on CUDA/MPS."
                ev["precision"] = {"headline": f"{b / a:.1f}×", "title": "bf16 training speedup on " + ("the Apple GPU (MPS)" if r["environment"]["device"] == "mps" else "the GPU"),
                                   "text": text, "bars": [["fp32", a], ["bf16", b]]}
                break
    if "precision" not in ev and cpu_ratio:
        ev["precision"] = {"headline": f"{cpu_ratio:.0f}× slower", "title": "bf16 autocast on this CPU",
                           "text": "Low-precision matmul has no fast path here; AMP stays off on CPU.", "bars": None}
    return ev


def build_headline(perf, verif, studies):
    """The short results table embedded in README.md (all values looked up, none typed)."""
    name = lambda r: hw(r["environment"])  # noqa: E731
    rows = []
    if verif:
        v = verif[0]
        pt, eq = v["pytest"], v["equivalence"]
        rows.append(["Test suite", f"**{pt['passed']} passed**, {pt['failed']} failed, {pt['skipped']} skipped "
                                   f"(skipped = GPU-only tests)"])
        rows.append(["DDP / FSDP2 = single process", f"max parameter difference **{max(e['max_abs_param_diff'] for e in eq):.1e}** "
                     f"over {len(eq)} configurations (up to {max(e['world'] for e in eq)} ranks, with gradient accumulation; "
                     f"{eq[0]['backend']})"])
    for st in studies:
        s_ = st["study"]
        base = s_["variants"].get("baseline (LayerNorm, SDPA attention)")
        if base:
            b = s_["baselines"]
            rows.append(["Language-model quality", f"val loss **{base['mean']:.3f} +- {base['std']:.3f}** nats/char "
                         f"({base['bits_per_char_mean']:.2f} bits/char, {len(s_['seeds'])} seeds, {s_['steps']} steps) vs "
                         f"unigram {b['unigram_nats']:.2f} and bigram {b['bigram_nats']:.2f}"])
        break
    for r in perf:
        dec = r["suites"].get("decode")
        if dec and dec["status"] == "ok" and r["environment"]["device"] == "cpu":
            ok = [x for x in dec["rows"] if x[-1] == "yes"]
            lo, hi = min(x[5] for x in ok), max(x[5] for x in ok)
            rows.append(["KV-cache decoding", f"**{lo:.1f}x - {hi:.1f}x** faster than recomputing, output identical in "
                                              f"{len(ok)}/{len(dec['rows'])} configurations ({name(r)}, CPU)"])
            break
    for r in perf:
        att = r["suites"].get("attention")
        if att and att["status"] == "ok":
            last = att["rows"][-1]
            rows.append([f"SDPA attention ({r['environment']['device']})", f"{last[3]}x vs explicit softmax at T={last[0]}; "
                                                                            f"max |diff| {last[4]}"])
    for r in perf:
        t = r["suites"].get("train")
        if t and t["status"] == "ok":
            big = [x for x in t["rows"] if x[1] == "SDPA + LayerNorm"][-1]
            rows.append([f"Training throughput ({r['environment']['device']})",
                         f"{big[3]:,.0f} tokens/s ({big[0]} model, {name(r)})"])
        p = r["suites"].get("precision")
        if p and p["status"] == "ok":
            ms = {x[0]: x[1] for x in p["rows"] if isinstance(x[1], (int, float))}
            if "fp32" in ms and "bf16 autocast" in ms:
                ratio = ms["fp32"] / ms["bf16 autocast"]
                rows.append([f"bf16 autocast matmul ({r['environment']['device']})",
                             f"{ratio:.1f}x faster" if ratio >= 1 else f"{1 / ratio:.0f}x **slower** (so AMP is off on CPU)"])
    env = (verif or perf)[0]["environment"] if (verif or perf) else None
    head = f"Measured on **{name((verif or perf)[0])}**, PyTorch {env['torch']}, commit `{env.get('git_commit')}`." if env else ""
    return head + "\n\n" + md_table(["Area", "Result"], rows) if rows else ""


def main() -> None:
    verif, studies, perf = load("verification-*.json"), load("study-*.json"), load("*.json")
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
        rows = [[e["strategy"].upper(), e["world"], e["accum"], e["backend"], f"{e['max_abs_param_diff']:.1e}",
                 "PASS" if e["passed"] else "FAIL"] for e in v["equivalence"]]
        L += ["Distributed training vs a single process on identical global batches (4 SGD steps, every "
              "parameter compared; tolerance 1e-5):", "",
              md_table(["strategy", "ranks", "grad-accum", "backend", "max abs param diff", "result"], rows), ""]
    if not verif:
        L += ["_Run `python scripts/verify_all.py`._", ""]

    L += ["## 2. Training study", ""]
    for s in studies:
        st = s["study"]
        b = st["baselines"]
        L += [f"**{s['label']}** - {env_line(s['environment'])}", "",
              f"{st['steps']} steps of `{st['config']}` on `{st['device']}`, seeds {st['seeds']}, corpus "
              f"{st['corpus_chars']:,} chars (sha256 `{st['corpus_sha256'][:16]}...`).", "",
              f"Reference points (nats/char): uniform {b['uniform_nats']:.3f}, unigram {b['unigram_nats']:.3f}, "
              f"bigram {b['bigram_nats']:.3f}.", ""]
        rows = [[n, f"{v['mean']:.4f} +- {v['std']:.4f}", f"{v['bits_per_char_mean']:.3f}",
                 ", ".join(f"{x:.3f}" for x in v["val_loss"])] for n, v in st["variants"].items()]
        L += [md_table(["variant", "val loss (nats) mean +- std", "bits/char", "per-seed"], rows), ""]
    if not studies:
        L += ["_Run `python scripts/run_study.py`._", ""]

    L += ["## 3. Performance", ""]
    for r in perf:
        L += [f"### {r['label']}", "", env_line(r["environment"]) + (" - quick mode" if r.get("quick") else ""), ""]
        for name, res in r["suites"].items():
            if res["status"] == "ok":
                L += [f"**{res['title']}**", "", md_table(res["columns"], res["rows"]), ""]
                if res.get("note"):
                    L += [f"_{res['note']}_", ""]
            else:
                L += [f"**{res['title']}** - _{res['status']}: {res['reason']}_", ""]
    if not perf:
        L += ["_Run `python benchmarks/run_all.py`._", ""]

    evidence = build_evidence(perf, verif)
    with open(os.path.join(HERE, "..", "webapp", "evidence.json"), "w", encoding="utf-8") as f:
        json.dump(evidence, f, indent=2)

    readme = os.path.join(HERE, "..", "README.md")
    text = open(readme, encoding="utf-8").read()
    a, b = "<!-- RESULTS:START -->", "<!-- RESULTS:END -->"
    if a in text and b in text:
        head = build_headline(perf, verif, studies)
        new = text[: text.index(a) + len(a)] + "\n" + head + "\n" + text[text.index(b):]
        open(readme, "w", encoding="utf-8").write(new)

    path = os.path.join(HERE, "RESULTS.md")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(L).rstrip() + "\n")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
