"""Launch a training job, watch it, and restart it from the last checkpoint when it fails.

Detection
  * process exit      a rank that exits non-zero (crash, SIGKILL, uncaught exception) is seen at the next poll
  * heartbeat timeout every rank publishes (step, phase, time) as it works; if any rank's newest beat is older
                      than ``hb_timeout`` while its process is alive, the job is hung. The ranks that made the
                      least progress are the suspects (``worker.diagnose_hang``).
  * collective timeout (in the worker) a rank blocked in a collective longer than ``collective_timeout_s`` raises;
                      this is the backstop when heartbeat monitoring is off (``hb_timeout=None``).

Recovery: kill every remaining rank, start a fresh attempt (new rendezvous port); workers resume from the
newest committed checkpoint. After ``max_restarts`` failed attempts the job is reported as failed.
"""

from __future__ import annotations

import json
import multiprocessing as mp
import os
import signal
import socket
import time

from .worker import FTConfig, diagnose_hang, read_heartbeats, worker_main


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _read_jsonl(path: str) -> list[dict]:
    if not os.path.exists(path):
        return []
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                pass  # a line cut off by a kill
    return out


def describe_exit(code: int | None) -> str:
    if code is None:
        return "running"
    if code < 0:
        try:
            return f"killed by {signal.Signals(-code).name}"
        except ValueError:
            return f"killed by signal {-code}"
    return f"exit code {code}"


class Supervisor:
    def __init__(self, cfg: FTConfig, run_dir: str, faults=(), max_restarts: int = 3, hb_timeout: float | None = 4.0,
                 startup_timeout: float = 90.0, poll: float = 0.05, grace: float = 2.0):
        self.cfg, self.run_dir = cfg, run_dir
        self.faults = list(faults)
        self.max_restarts, self.hb_timeout, self.startup_timeout = max_restarts, hb_timeout, startup_timeout
        self.poll, self.grace = poll, grace
        os.makedirs(run_dir, exist_ok=True)

    # -------------------------------------------------------------- one attempt
    def _launch(self, attempt: int):
        ctx = mp.get_context("spawn")
        port = _free_port()
        procs = [ctx.Process(target=worker_main, daemon=True,
                             args=(r, self.cfg.to_dict(), port, self.run_dir, attempt, [f.to_dict() for f in self.faults]))
                 for r in range(self.cfg.world)]
        for p in procs:
            p.start()
        return procs

    def _stop(self, procs) -> None:
        for p in procs:
            if p.is_alive():
                p.terminate()
        deadline = time.time() + self.grace
        for p in procs:
            p.join(max(0.0, deadline - time.time()))
        for p in procs:
            if p.is_alive():
                p.kill()
        for p in procs:
            p.join()

    def _watch(self, procs, attempt: int, t_launch: float):
        """Block until the attempt succeeds or fails. Returns ("ok", None) or ("failed", info)."""
        while True:
            now = time.time()
            codes = [p.exitcode for p in procs]
            failed = [r for r, c in enumerate(codes) if c not in (None, 0)]
            if failed:
                return "failed", {"kind": "exit", "ranks": failed, "detail": [describe_exit(codes[r]) for r in failed],
                                  "detected_at": now}
            if all(c == 0 for c in codes):
                return "ok", None
            if self.hb_timeout is not None:
                beats = read_heartbeats(self.run_dir, self.cfg.world, attempt)
                for r, p in enumerate(procs):
                    if codes[r] == 0:
                        continue
                    b = beats.get(r)
                    limit = self.hb_timeout if b else self.startup_timeout
                    last = b["t"] if b else t_launch
                    if now - last > limit and not (b and b["phase"] == "done"):
                        suspects = diagnose_hang(beats, self.cfg.world)
                        return "failed", {"kind": "heartbeat_timeout", "ranks": suspects, "stale_rank": r,
                                          "detail": [f"no heartbeat for {now - last:.1f}s"], "detected_at": now}
            time.sleep(self.poll)

    # -------------------------------------------------------------- the job
    def run(self) -> dict:
        t_start = time.time()
        attempts = []
        for attempt in range(self.max_restarts + 1):
            t_launch = time.time()
            procs = self._launch(attempt)
            status, info = self._watch(procs, attempt, t_launch)
            if status == "ok":
                for p in procs:
                    p.join()
                attempts.append({"attempt": attempt, "outcome": "completed", "launched_at": t_launch})
                break
            injected = [i for i in _read_jsonl(os.path.join(self.run_dir, "injections.jsonl")) if i["attempt"] == attempt]
            t_inject = min((i["t"] for i in injected), default=None)
            self._stop(procs)
            attempts.append({"attempt": attempt, "outcome": "failed", "launched_at": t_launch,
                             "stopped_at": time.time(), "injected_at": t_inject,
                             "detect_latency_s": (info["detected_at"] - t_inject) if t_inject else None, **info})
        completed = attempts[-1]["outcome"] == "completed"
        return {"completed": completed, "restarts": len(attempts) - 1, "attempts": attempts,
                "wall_s": time.time() - t_start, **self._summarize(attempts)}

    # -------------------------------------------------------------- results
    def _summarize(self, attempts) -> dict:
        losses = _read_jsonl(os.path.join(self.run_dir, "losses.jsonl"))
        by_step: dict[int, dict] = {}
        for rec in losses:  # later attempts overwrite earlier ones: the surviving curve
            by_step[rec["step"]] = rec
        recomputed = len(losses) - len(by_step)
        events = _read_jsonl(os.path.join(self.run_dir, "events.jsonl"))
        # time from detection to the first step the next attempt completes
        for a, nxt in zip(attempts, attempts[1:]):
            first = next((r["t"] for r in losses if r["attempt"] == nxt["attempt"]), None)
            a["recovery_s"] = (first - a["detected_at"]) if first else None
            starts = [e for e in events if e["event"] == "start" and e["attempt"] == nxt["attempt"]]
            a["resumed_at_step"] = starts[0]["resume_step"] if starts else None
        return {"curve": [by_step[s]["loss"] for s in sorted(by_step)], "steps_done": len(by_step),
                "recomputed_steps": recomputed, "events": events,
                "straggler_events": [e for e in events if e["event"] in ("straggler", "recovered")],
                "checkpoint_seconds": [e["seconds"] for e in events if e["event"] == "checkpoint"],
                "fwd_times": [by_step[s]["fwd_s"] for s in sorted(by_step)]}
