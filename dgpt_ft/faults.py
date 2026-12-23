"""Failure injection: what goes wrong, in which rank, at which step, in which attempt.

A fault fires only in the supervisor attempt it names (default: the first), so the restarted run is
clean and recovery can be observed.

  kill        the rank's process dies (SIGKILL) at the start of the step   - a crashed node / OOM-kill
  exception   the rank raises at the start of the step                      - a bug, a bad batch
  hang        the rank stops after its forward pass and never calls backward - peers block in the gradient all-reduce
  slow        the rank takes ``seconds`` longer in its forward pass for every step in [step, until_step]  - a straggler
  kill_in_checkpoint  rank 0 dies after writing the model file but before the checkpoint is committed
"""

from __future__ import annotations

import os
import signal
import time
from dataclasses import asdict, dataclass

KINDS = ("kill", "exception", "hang", "slow", "kill_in_checkpoint")
PHASE = {"kill": "begin", "exception": "begin", "slow": "forward", "hang": "after_forward",
         "kill_in_checkpoint": "checkpoint"}


@dataclass(frozen=True)
class Fault:
    kind: str
    rank: int
    step: int
    attempt: int = 0
    until_step: int | None = None  # slow: last affected step (inclusive); default = only ``step``
    seconds: float = 0.0  # slow: extra time per step

    def __post_init__(self):
        if self.kind not in KINDS:
            raise ValueError(f"unknown fault kind {self.kind!r}; expected one of {KINDS}")
        if self.kind == "slow" and self.seconds <= 0:
            raise ValueError("a slow fault needs seconds > 0")

    @property
    def phase(self) -> str:
        return PHASE[self.kind]

    def active(self, rank: int, step: int, attempt: int, phase: str) -> bool:
        if (self.rank, self.attempt, self.phase) != (rank, attempt, phase):
            return False
        last = self.until_step if (self.kind == "slow" and self.until_step is not None) else self.step
        return self.step <= step <= last

    def to_dict(self) -> dict:
        return asdict(self)

    @staticmethod
    def from_dict(d: dict) -> "Fault":
        return Fault(**d)


def active_faults(faults, rank: int, step: int, attempt: int, phase: str) -> list[Fault]:
    return [f for f in faults if f.active(rank, step, attempt, phase)]


def log_injection(run_dir: str, fault: Fault, attempt: int) -> None:
    """Record the wall-clock instant a fault fires (detection latency is measured from here)."""
    path = os.path.join(run_dir, "injections.jsonl")
    import json

    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps({"t": time.time(), "attempt": attempt, **fault.to_dict()}) + "\n")
        f.flush()
        os.fsync(f.fileno())


def fire(fault: Fault, run_dir: str, attempt: int) -> None:
    """Carry the fault out. ``kill``/``hang``/``exception`` do not return."""
    if fault.kind == "slow":  # not logged per step: it is a condition, not an event
        time.sleep(fault.seconds)
        return
    log_injection(run_dir, fault, attempt)
    if fault.kind in ("kill", "kill_in_checkpoint"):
        os.kill(os.getpid(), signal.SIGKILL)
    elif fault.kind == "exception":
        raise RuntimeError(f"injected failure on rank {fault.rank} at step {fault.step}")
    elif fault.kind == "hang":
        while True:
            time.sleep(3600)
