"""Checkpoints that are either complete or absent.

``save_checkpoint`` writes the model file and the optimizer/RNG file separately (each atomically);
a process killed between the two leaves a new model next to an old optimizer. Here each checkpoint
goes in its own directory and only an atomic rename of the ``LATEST`` pointer makes it visible, so a
restart always finds a consistent (model, optimizer, step) triple.
"""

from __future__ import annotations

import os
import shutil

from checkpoint_utils import load_checkpoint, save_checkpoint


def _dir(run_dir: str, step: int) -> str:
    return os.path.join(run_dir, "ckpt", f"step-{step:06d}")


def save_atomic(run_dir: str, step: int, model, optimizer, model_config, between_files=None, keep: int = 2) -> str:
    """Write checkpoint ``step`` and commit it. ``between_files`` is called after the first file is on disk."""
    d = _dir(run_dir, step)
    shutil.rmtree(d, ignore_errors=True)  # a half-written directory from an earlier crash
    os.makedirs(d)
    path = os.path.join(d, "ckpt.pt")
    save_checkpoint(path, model, None, step, model_config)  # model file only
    if between_files:
        between_files()
    save_checkpoint(path, model, optimizer, step, model_config)  # rewrites the model file, adds the train state
    tmp = os.path.join(run_dir, "ckpt", "LATEST.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(str(step))
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, os.path.join(run_dir, "ckpt", "LATEST"))  # the commit point
    for old in sorted(p for p in os.listdir(os.path.join(run_dir, "ckpt")) if p.startswith("step-"))[:-keep]:
        shutil.rmtree(os.path.join(run_dir, "ckpt", old), ignore_errors=True)
    return path


def latest(run_dir: str):
    """(step, checkpoint path) of the newest committed checkpoint, or None."""
    pointer = os.path.join(run_dir, "ckpt", "LATEST")
    if not os.path.exists(pointer):
        return None
    step = int(open(pointer, encoding="utf-8").read().strip())
    path = os.path.join(_dir(run_dir, step), "ckpt.pt")
    return (step, path) if os.path.exists(path) else None


def restore(run_dir: str, model, optimizer) -> int:
    """Load the newest committed checkpoint; returns the step to resume at (0 if there is none)."""
    found = latest(run_dir)
    if found is None:
        return 0
    step, path = found
    load_checkpoint(path, model, optimizer)
    return step + 1
