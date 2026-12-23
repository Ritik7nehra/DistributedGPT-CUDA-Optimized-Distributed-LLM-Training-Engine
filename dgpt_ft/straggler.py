"""Per-rank step-time telemetry -> straggler detection.

Each rank reports how long its *forward pass* took. That is the right signal under data parallelism:
the forward pass has no collective in it, so a slow rank's number is its own, whereas backward (and
therefore total step time) includes waiting for the slowest peer and is identical on every rank.

A rank is a straggler when its time exceeds ``threshold`` x the median of the *other* ranks (with
two ranks, "the other one") by at least ``min_excess_s`` for ``consecutive`` steps in a row. It is
reported once when it becomes one and once when it recovers.
"""

from __future__ import annotations

import statistics
from dataclasses import dataclass


@dataclass
class Event:
    kind: str  # "straggler" | "recovered"
    rank: int
    step: int
    ratio: float  # this rank / median of the others, at the step the event fired

    def to_dict(self) -> dict:
        return {"kind": self.kind, "rank": self.rank, "step": self.step, "ratio": self.ratio}


class StragglerDetector:
    def __init__(self, world: int, threshold: float = 1.5, consecutive: int = 3, min_excess_s: float = 0.002):
        if world < 2:
            raise ValueError("straggler detection needs at least two ranks")
        if threshold <= 1.0 or consecutive < 1:
            raise ValueError("threshold must exceed 1 and consecutive must be >= 1")
        self.world, self.threshold, self.consecutive, self.min_excess_s = world, threshold, consecutive, min_excess_s
        self._slow_run = [0] * world  # consecutive slow steps
        self._ok_run = [0] * world  # consecutive normal steps while flagged
        self.flagged: set[int] = set()

    def update(self, step: int, times: list[float]) -> list[Event]:
        if len(times) != self.world:
            raise ValueError(f"expected {self.world} times, got {len(times)}")
        events = []
        for r, t in enumerate(times):
            others = statistics.median(times[:r] + times[r + 1:])
            ratio = t / others if others > 0 else float("inf")
            slow = ratio > self.threshold and (t - others) >= self.min_excess_s
            if slow:
                self._slow_run[r] += 1
                self._ok_run[r] = 0
                if r not in self.flagged and self._slow_run[r] >= self.consecutive:
                    self.flagged.add(r)
                    events.append(Event("straggler", r, step, ratio))
            else:
                self._slow_run[r] = 0
                if r in self.flagged:
                    self._ok_run[r] += 1
                    if self._ok_run[r] >= self.consecutive:
                        self.flagged.discard(r)
                        self._ok_run[r] = 0
                        events.append(Event("recovered", r, step, ratio))
        return events


def detect_stragglers(history: list[list[float]], **kwargs) -> list[Event]:
    """``history[step][rank]`` forward times -> all events (offline analysis of a recorded run)."""
    if not history:
        return []
    det = StragglerDetector(len(history[0]), **kwargs)
    out = []
    for step, times in enumerate(history):
        out += det.update(step, times)
    return out
