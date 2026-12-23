"""Hardware / software fingerprint attached to every recorded result."""

from __future__ import annotations

import hashlib
import os
import platform
import subprocess
import sys

import torch


def pick_device(requested: str | None = None) -> str:
    """cuda > mps > cpu unless a device is requested explicitly."""
    if requested:
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def sync(device: str | torch.device) -> None:
    """Block until queued device work finishes (needed for honest timings)."""
    kind = torch.device(device).type
    if kind == "cuda":
        torch.cuda.synchronize()
    elif kind == "mps":
        torch.mps.synchronize()


def file_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# Paths a benchmark / training run (re)writes. A modification there is the run's own output, not a code change.
RUN_OUTPUTS = ("benchmarks/results", "benchmarks/RESULTS.md", "README.md", "webapp/evidence.json", "runs", "data")
DIRTY_STATUS_ARGS = ("status", "--porcelain", "--untracked-files=no", "--", ".",
                     *(f":(exclude){p}" for p in RUN_OUTPUTS))


def _git(*args: str) -> str | None:
    try:
        root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
        out = subprocess.check_output(["git", "-C", root, *args], text=True, stderr=subprocess.DEVNULL)
        return out.strip()
    except Exception:
        return None


def _cpu_model() -> str | None:
    try:
        if sys.platform == "darwin":
            return subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
        if os.path.exists("/proc/cpuinfo"):
            with open("/proc/cpuinfo", encoding="utf-8") as f:
                for line in f:
                    if line.startswith("model name"):
                        return line.split(":", 1)[1].strip()
    except Exception:
        pass
    return platform.processor() or None


def _ram_gb() -> float | None:
    try:
        if sys.platform == "darwin":
            return round(int(subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True)) / 2**30, 1)
        with open("/proc/meminfo", encoding="utf-8") as f:
            return round(int(f.readline().split()[1]) / 2**20, 1)
    except Exception:
        return None


def collect_environment(device: str | None = None) -> dict:
    dev = pick_device(device)
    env = {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "cpu_model": _cpu_model(),
        "cpu_count": os.cpu_count(),
        "ram_gb": _ram_gb(),
        "device": dev,
        "git_commit": _git("rev-parse", "--short", "HEAD"),
        # source changes only: files the run itself writes must not make the fingerprint claim "+local
        # changes" - untracked ones (first T4 run) and re-recorded tracked ones (second T4 run, same label)
        "git_dirty": bool(_git(*DIRTY_STATUS_ARGS)),
    }
    if dev.startswith("cuda") and torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        env.update(
            gpu_name=props.name,
            gpu_count=torch.cuda.device_count(),
            gpu_mem_gb=round(props.total_memory / 2**30, 1),
            cuda=torch.version.cuda,
            cudnn=torch.backends.cudnn.version(),
            nccl=".".join(map(str, torch.cuda.nccl.version())) if hasattr(torch.cuda, "nccl") else None,
        )
    return env
