"""Weight transfer from the learner to the rollout workers (same host: shared memory).

The learner copies its parameters into shared-memory tensors under a lock and bumps a version
counter; a worker that sees a newer version copies them into its own model before its next job.
Both copies are timed, and so is the time spent waiting for the lock, because that wait is the
part of weight sync that grows when the learner publishes while workers are reading.

Across machines the same role is played by a broadcast (NCCL or a parameter server); the cost
measured here is the memory-copy floor of that, not a network figure.
"""

from __future__ import annotations

import time



class WeightStore:
    def __init__(self, ctx, state_dict: dict):
        self.tensors = {k: v.detach().clone().share_memory_() for k, v in state_dict.items()}
        self.version = ctx.Value("q", 0)
        self.lock = ctx.Lock()
        self.nbytes = sum(v.numel() * v.element_size() for v in self.tensors.values())

    def current_version(self) -> int:
        return self.version.value

    def publish(self, model) -> dict:
        """Copy ``model``'s weights in and bump the version. Returns timings."""
        src = model.state_dict()
        t0 = time.perf_counter()
        with self.lock:
            t_locked = time.perf_counter()
            for k, v in self.tensors.items():
                v.copy_(src[k].detach())
            self.version.value += 1
            version = self.version.value
        t1 = time.perf_counter()
        return {"version": version, "seconds": t1 - t0, "wait_seconds": t_locked - t0, "bytes": self.nbytes}

    def fetch(self, model, have_version: int) -> dict | None:
        """Load the newest weights into ``model`` if the store has moved past ``have_version``."""
        if self.version.value == have_version:
            return None
        t0 = time.perf_counter()
        with self.lock:
            t_locked = time.perf_counter()
            model.load_state_dict(self.tensors)
            version = self.version.value
        t1 = time.perf_counter()
        return {"version": version, "seconds": t1 - t0, "wait_seconds": t_locked - t0, "bytes": self.nbytes}


def state_checksum(model) -> float:
    """Order-independent fingerprint of the weights (tests use it to prove a worker holds the learner's weights)."""
    return float(sum(p.detach().double().sum() for p in model.state_dict().values()))
