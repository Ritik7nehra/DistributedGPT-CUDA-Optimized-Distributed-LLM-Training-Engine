"""Run the whole correctness battery and record it as JSON (benchmarks/results/verification-*.json).

    python scripts/verify_all.py [--label NAME]

* the pytest suite (GPU-marked tests run automatically when CUDA is present)
* DDP and FSDP2 parameter-equivalence against a single process (Gloo on CPU, NCCL when >= 2 GPUs)

Exit status is non-zero if anything fails, so it can gate CI or a cluster job.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import socket
import subprocess
import sys
import time

import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path[:0] = [os.path.join(ROOT, "src"), ROOT]

from dgpt_dist.verify_equivalence import check_equivalence  # noqa: E402
from envinfo import collect_environment  # noqa: E402


def parse_failures(output: str, limit: int = 30) -> list[dict]:
    """Failed / errored test ids from pytest's short summary (``-rfE``): [{"kind", "test", "message"}]."""
    found = []
    for line in output.splitlines():
        m = re.match(r"^(FAILED|ERROR) (\S+)(?: - (.*))?$", line.strip())
        if m:
            found.append({"kind": m.group(1), "test": m.group(2), "message": (m.group(3) or "")[:300]})
    return found[:limit]


def run_pytest() -> dict:
    t = time.perf_counter()
    r = subprocess.run([sys.executable, "-m", "pytest", "tests", "-q", "-p", "no:cacheprovider", "-rfE", "--tb=short"],
                       cwd=ROOT, capture_output=True, text=True)
    lines = [ln for ln in r.stdout.strip().splitlines() if ln.strip()]
    tail = lines[-1] if lines else r.stderr[-300:]
    count = lambda word: int((re.search(rf"(\d+) {word}", tail) or [0, 0])[1])  # noqa: E731
    out = {"passed": count("passed"), "failed": count("failed"), "skipped": count("skipped"),
           "errors": count("error"), "summary": tail, "seconds": round(time.perf_counter() - t, 1),
           "ok": r.returncode == 0}
    if r.returncode != 0:  # keep enough to diagnose a failure from the evidence bundle alone
        out["failed_tests"] = parse_failures(r.stdout)
        out["output_tail"] = "\n".join(r.stdout.strip().splitlines()[-80:])[-8000:]
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--label", default=None)
    p.add_argument("--out-dir", default=os.path.join(ROOT, "benchmarks", "results"))
    a = p.parse_args()

    n_gpu = torch.cuda.device_count()
    backend = "nccl" if n_gpu >= 2 else "gloo"
    env = collect_environment()
    label = a.label or f"{socket.gethostname().split('.')[0].lower()}-{env['device']}"

    print("running pytest ...")
    pytest_res = run_pytest()
    print(" ", pytest_res["summary"])
    for f in pytest_res.get("failed_tests", []):
        print(f"    {f['kind']} {f['test']}" + (f" - {f['message']}" if f["message"] else ""))

    equivalence = []
    configs = [("ddp", 2, 1), ("ddp", 2, 2), ("fsdp", 2, 1), ("fsdp", 2, 2)]
    if (n_gpu >= 4) or (backend == "gloo"):
        configs.append(("ddp", 4, 1))
    for strategy, world, accum in configs:
        r = check_equivalence(world=world, accum=accum, strategy=strategy, backend=backend)
        equivalence.append(r)
        print(f"  {strategy} world={world} accum={accum} [{backend}]: max|dparam|={r['max_abs_param_diff']:.2e} "
              f"{'PASS' if r['passed'] else 'FAIL'}")

    ok = pytest_res["ok"] and all(r["passed"] for r in equivalence)
    out = {"label": label, "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "environment": env,
           "pytest": pytest_res, "equivalence": equivalence, "all_passed": ok}
    os.makedirs(a.out_dir, exist_ok=True)
    path = os.path.join(a.out_dir, f"verification-{label}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"{'ALL CHECKS PASSED' if ok else 'FAILURES'} -> {path}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
