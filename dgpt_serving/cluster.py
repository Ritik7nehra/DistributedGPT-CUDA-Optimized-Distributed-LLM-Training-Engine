"""Several engine replicas behind a load balancer, driven by a discrete-event loop.

Each replica has its own virtual clock that advances by the time its engine iterations take (real
measured compute, or a cost model in tests). Replicas are *simulated as running in parallel on
separate devices*: while one replica computes, the others' clocks are unaffected. That is the
assumption to keep in mind when reading cluster results from a single machine.

Load-balancing policies
  round_robin      - cycle through replicas; ignores load and cache contents
  least_loaded     - fewest outstanding (waiting + running) requests
  prefix_affinity  - requests whose first tokens match go to the same replica so its prefix cache
                     keeps hitting; falls back to least_loaded when that replica is much busier
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .engine import Engine, Request
from .metrics import summarize


@dataclass
class Replica:
    index: int
    engine: Engine
    clock: float = 0.0
    busy: float = 0.0
    requests: list[Request] = field(default_factory=list)


class LoadBalancer:
    POLICIES = ("round_robin", "least_loaded", "prefix_affinity")

    def __init__(self, policy: str = "least_loaded", affinity_tokens: int = 16, slack: int = 8):
        if policy not in self.POLICIES:
            raise ValueError(f"unknown policy {policy!r}; expected one of {self.POLICIES}")
        self.policy, self.affinity_tokens, self.slack = policy, affinity_tokens, slack
        self._next = 0

    def pick(self, req: Request, replicas: list[Replica]) -> Replica:
        least = min(replicas, key=lambda r: (r.engine.outstanding(), r.index))
        if self.policy == "round_robin":
            r = replicas[self._next % len(replicas)]
            self._next += 1
            return r
        if self.policy == "least_loaded" or len(replicas) == 1:
            return least
        home = replicas[hash(tuple(req.prompt[: self.affinity_tokens])) % len(replicas)]
        return home if home.engine.outstanding() <= least.engine.outstanding() + self.slack else least


def simulate(requests: list[Request], engines: list[Engine], policy: str = "least_loaded", **lb_kwargs) -> dict:
    """Replay ``requests`` (sorted by arrival) through ``engines``; return summary metrics."""
    reps = [Replica(i, e) for i, e in enumerate(engines)]
    lb = LoadBalancer(policy, **lb_kwargs)
    pending = sorted(requests, key=lambda r: r.arrival)
    i = 0
    while True:
        next_arrival = pending[i].arrival if i < len(pending) else float("inf")
        busy = [r for r in reps if r.engine.has_work()]
        if not busy and i >= len(pending):
            break
        runner = min(busy, key=lambda r: (r.clock, r.index)) if busy else None
        if runner is not None and runner.clock <= next_arrival:
            res = runner.engine.step(runner.clock)
            if not res.progressed:
                raise RuntimeError("scheduler stalled: work is queued but nothing can be scheduled")
            runner.clock += res.elapsed
            runner.busy += res.elapsed
        else:
            req = pending[i]
            i += 1
            target = lb.pick(req, reps)
            if not target.engine.has_work():
                target.clock = max(target.clock, req.arrival)  # an idle replica wakes up at the arrival
            req.replica = target.index
            target.requests.append(req)
            target.engine.add_request(req, req.arrival)
    makespan = max([r.clock for r in reps] + [0.0]) - min((r.arrival for r in requests), default=0.0)
    out = summarize(requests, makespan)
    out["replicas"] = [{"index": r.index, "requests": len(r.requests), "busy_fraction": r.busy / makespan if makespan else 0.0,
                        **{k: v for k, v in r.engine.metrics().items()
                           if k in ("mean_decode_batch", "mean_fragmentation", "prefix_hit_rate", "preemptions",
                                    "peak_block_utilization")}} for r in reps]
    out["policy"] = policy
    return out
