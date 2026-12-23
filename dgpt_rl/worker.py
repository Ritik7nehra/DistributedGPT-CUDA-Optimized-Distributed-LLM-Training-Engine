"""A rollout worker: a model replica driven by the continuous-batching engine.

Jobs arrive on a queue as lists of (request id, prompt, seed). Before each job the worker loads the
newest weights if the learner has published any; the job then runs entirely on those weights, and the
result is tagged with their version. Staleness is therefore decided when a job *starts*.
"""

from __future__ import annotations

import time

import torch

from dgpt_serving.engine import Engine, EngineConfig, Request
from model import GPT, GPTConfig

from .task import EOS, VOCAB_SIZE


def build_model(cfg) -> GPT:
    return GPT(GPTConfig(vocab_size=VOCAB_SIZE, block_size=cfg.block_size, n_layer=cfg.n_layer, n_head=cfg.n_head,
                         n_embd=cfg.n_embd, dropout=0.0))


def run_job(engine: Engine, items, max_new: int, slowdown: float = 1.0) -> dict:
    """Generate completions for ``items`` = [(req_id, prompt, seed)] with temperature-1 sampling."""
    reqs = [Request(i, p, max_new, temperature=1.0, seed=s, eos_id=EOS) for i, p, s in items]
    for r in reqs:
        engine.add_request(r)
    busy, steps, t = 0.0, 0, 0.0
    while engine.has_work():
        res = engine.step(t)
        steps += 1
        busy += res.elapsed
        t += res.elapsed
        if slowdown > 1.0:  # a slower device: every step takes `slowdown` times as long
            time.sleep(res.elapsed * (slowdown - 1.0))
            busy += res.elapsed * (slowdown - 1.0)
    tokens = sum(len(r.output) for r in reqs)
    # share of the job's requests still generating, averaged over engine iterations: 1.0 = no tail, low = a few long
    # rollouts running alone while the rest of the batch is already done
    return {"items": [(r.id, r.output, r.logprobs) for r in reqs], "busy_s": busy, "steps": steps, "tokens": tokens,
            "occupancy": tokens / max(1, steps * len(reqs))}


def rollout_worker(wid: int, cfg, store, task_q, result_q) -> None:
    torch.set_num_threads(cfg.worker_threads)
    model = build_model(cfg).eval()
    version = -1
    engine = Engine(model, EngineConfig(block_size=8, num_blocks=1024, max_num_seqs=128, max_prefill_tokens=1 << 14))
    slowdown = cfg.slow_worker[1] if cfg.slow_worker and cfg.slow_worker[0] == wid else 1.0
    idle, last_done = 0.0, time.perf_counter()
    load_total = wait_total = 0.0
    result_q.put({"kind": "ready", "worker": wid})
    while True:
        msg = task_q.get()
        if msg is None:
            return
        t_in = time.perf_counter()
        idle += t_in - last_done
        job_id, items = msg
        sync_info = store.fetch(model, version)
        if sync_info:
            version = sync_info["version"]
            load_total += sync_info["seconds"]
            wait_total += sync_info["wait_seconds"]
        out = run_job(engine, items, cfg.max_new, slowdown)
        t_out = time.perf_counter()
        last_done = t_out
        result_q.put({"kind": "result", "job": job_id, "worker": wid, "version": version, "wall_s": t_out - t_in,
                      "idle_total_s": idle, "load_s": sync_info["seconds"] if sync_info else 0.0,
                      "load_wait_s": sync_info["wait_seconds"] if sync_info else 0.0, **out})
