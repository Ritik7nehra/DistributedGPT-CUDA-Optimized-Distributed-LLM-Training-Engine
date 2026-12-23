"""Continuous-batching inference engine over a paged KV cache.

One ``step`` of the engine is one scheduler iteration:

  1. *admit* waiting requests (FCFS) while the batch has room and the cache has blocks for the
     whole prompt (minus any prefix-cache hit); each admitted request is prefilled and emits its
     first token,
  2. *decode* one token for every sequence that was already running, as one batch,
  3. if the cache runs out of blocks while sequences grow, *preempt* the most recently admitted
     sequence: its blocks are freed and it re-enters the front of the queue; when it is admitted
     again its prompt plus the tokens generated so far are re-prefilled (recompute preemption),
     which for greedy decoding reproduces exactly the tokens it would have produced.

Admission control: requests that can never fit (longer than the model's context or than the whole
cache) are rejected immediately, and a bounded queue sheds load instead of growing without limit.

``policy="static"`` is the baseline: new requests are admitted only when nothing is running, so
every batch runs to completion before the next one starts (head-of-line blocking). Finished
sequences leave the batch immediately, which is kinder to the baseline than real static batching
(which keeps computing padding); the comparison therefore understates continuous batching.

Time. ``step(now)`` returns how long the iteration took and stamps every event with ``now`` plus
the time spent so far in the step. By default that is measured wall time (device-synchronised);
tests pass ``cost_fn`` to substitute a deterministic cost model while still running the real model.
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F

from envinfo import sync
from .paged_cache import PagedKVCache


@dataclass
class Request:
    id: int
    prompt: list[int]
    max_new_tokens: int
    arrival: float = 0.0
    temperature: float = 0.0  # 0 = greedy
    seed: int = 0
    eos_id: int | None = None
    # --- filled in by the engine
    output: list[int] = field(default_factory=list)
    logprobs: list[float] = field(default_factory=list)  # log P(token) under the distribution it was sampled from
    token_times: list[float] = field(default_factory=list)
    status: str = "new"  # new | waiting | running | finished | rejected
    reject_reason: str | None = None
    finish_time: float | None = None
    preemptions: int = 0
    cached_tokens: int = 0  # prompt tokens served from the prefix cache (last admission)
    replica: int | None = None
    _gen: torch.Generator | None = None

    @property
    def first_token_time(self) -> float | None:
        return self.token_times[0] if self.token_times else None


@dataclass
class EngineConfig:
    block_size: int = 16
    num_blocks: int = 256
    max_num_seqs: int = 16
    policy: str = "continuous"  # continuous | static
    watermark: float = 0.0  # fraction of blocks kept free for running sequences to grow into
    max_prefill_tokens: int = 4096  # prompt tokens computed per step (at least one prompt is always admitted)
    max_queue: int | None = None  # waiting requests beyond this are shed
    enable_prefix_cache: bool = True


@dataclass
class StepResult:
    elapsed: float
    progressed: bool
    finished: list[Request]


class Engine:
    def __init__(self, model, config: EngineConfig | None = None, cost_fn=None):
        self.cfg = config or EngineConfig()
        if self.cfg.policy not in ("continuous", "static"):
            raise ValueError(f"unknown policy {self.cfg.policy!r}")
        self.model = model.eval()
        mc = model.config
        p = next(model.parameters())
        self.device, self.dtype = p.device, p.dtype
        self.cache = PagedKVCache(mc.n_layer, mc.n_head, mc.n_embd // mc.n_head, self.cfg.num_blocks,
                                  self.cfg.block_size, self.device, self.dtype, self.cfg.enable_prefix_cache)
        self.cost_fn = cost_fn
        self.waiting: deque[Request] = deque()
        self.running: list[Request] = []  # admission order: the last entry is the preemption victim
        self.reserve = int(self.cfg.watermark * self.cfg.num_blocks)
        self._steps = self._decode_batch_sum = self._frag_sum = 0
        self._peak_util = 0.0
        self.counters = {"admitted": 0, "rejected": 0, "finished": 0, "preemptions": 0,
                         "prefill_tokens": 0, "prefill_cached_tokens": 0, "decode_tokens": 0}

    # ------------------------------------------------------------------ public API
    def outstanding(self) -> int:
        return len(self.waiting) + len(self.running)

    def has_work(self) -> bool:
        return bool(self.waiting or self.running)

    def add_request(self, req: Request, now: float = 0.0) -> bool:
        """Queue ``req``; False if admission control rejected it (``req.reject_reason`` says why)."""
        mc = self.model.config
        total = len(req.prompt) + req.max_new_tokens
        reason = None
        if not req.prompt or req.max_new_tokens < 1:
            reason = "empty prompt or no tokens requested"
        elif total > mc.block_size:
            reason = f"{total} tokens exceeds the model context ({mc.block_size})"
        elif self.cache.blocks_for(total) > self.cfg.num_blocks:
            reason = "needs more KV-cache blocks than the whole cache has"
        elif self.cfg.max_queue is not None and len(self.waiting) >= self.cfg.max_queue:
            reason = "queue full (load shed)"
        if reason:
            req.status, req.reject_reason = "rejected", reason
            self.counters["rejected"] += 1
            return False
        req.status = "waiting"
        self.waiting.append(req)
        return True

    def step(self, now: float = 0.0) -> StepResult:
        elapsed = 0.0
        finished: list[Request] = []
        progressed = False
        decode_set = list(self.running)  # sequences that already have a token and need the next one

        # 1) admission + prefill
        budget = self.cfg.max_prefill_tokens
        admitted = 0
        can_admit = not (self.cfg.policy == "static" and self.running)
        while can_admit and self.waiting and len(self.running) < self.cfg.max_num_seqs:
            req = self.waiting[0]
            tokens = req.prompt + req.output  # a resumed request re-prefills what it already generated
            if admitted and len(tokens) > budget:
                break
            reserve = self.reserve if self.running else 0  # never starve an idle engine of its first request
            cached = self.cache.allocate(req.id, tokens, reserve)
            if cached is None:
                break  # FCFS: do not let later, smaller requests overtake the head of the queue
            self.waiting.popleft()
            req.status, req.cached_tokens = "running", cached
            dt, tok = self._prefill(req, tokens, cached)
            elapsed += dt
            budget -= len(tokens) - cached
            admitted += 1
            progressed = True
            self.counters["admitted"] += 1
            self.counters["prefill_tokens"] += len(tokens)
            self.counters["prefill_cached_tokens"] += cached
            self.running.append(req)
            self._emit(req, tok[0], tok[1], now + elapsed, finished)

        # 2) decode (with preemption when the cache is full)
        ready: list[Request] = []
        for r in decode_set:
            if r not in self.running:
                continue  # preempted while making room for an earlier sequence
            while not self.cache.append_slot(r.id):
                victim = self.running[-1]
                self._preempt(victim)
                if victim is r:
                    break
            if r in self.running:
                ready.append(r)
        ready = [r for r in ready if r in self.running]
        if ready:
            dt, toks = self._decode(ready)
            elapsed += dt
            progressed = True
            self.counters["decode_tokens"] += len(ready)
            self._decode_batch_sum += len(ready)
            for r, tok in zip(ready, toks):
                self._emit(r, tok[0], tok[1], now + elapsed, finished)

        self._steps += 1
        st = self.cache.stats()
        self._frag_sum += st["fragmentation"]
        self._peak_util = max(self._peak_util, st["utilization"])
        return StepResult(elapsed, progressed, finished)

    def metrics(self) -> dict:
        st = self.cache.stats()
        steps = max(1, self._steps)
        c = self.counters
        return {**c, "steps": self._steps, "mean_decode_batch": self._decode_batch_sum / steps,
                "mean_fragmentation": self._frag_sum / steps, "peak_block_utilization": self._peak_util,
                "prefix_hit_rate": st["prefix_hit_rate"]}

    # ------------------------------------------------------------------ internals
    def _timed(self, kind: str, size: int, fn):
        if self.cost_fn is not None:
            return self.cost_fn(kind, size), fn()
        sync(self.device)
        t = time.perf_counter()
        out = fn()
        sync(self.device)
        return time.perf_counter() - t, out

    def _emit(self, req: Request, tok: int, lp: float, t: float, finished: list[Request]) -> None:
        req.output.append(tok)
        req.logprobs.append(lp)
        req.token_times.append(t)
        if len(req.output) >= req.max_new_tokens or (req.eos_id is not None and tok == req.eos_id):
            req.status, req.finish_time = "finished", t
            self.cache.free(req.id)
            self.running.remove(req)
            self.counters["finished"] += 1
            finished.append(req)

    def _preempt(self, victim: Request) -> None:
        self.cache.free(victim.id)
        self.running.remove(victim)
        victim.status = "waiting"
        victim.preemptions += 1
        self.counters["preemptions"] += 1
        self.waiting.appendleft(victim)

    def _sample(self, logits: torch.Tensor, req: Request) -> tuple[int, float]:
        """(token, log-probability of that token under the distribution it was drawn from)."""
        if req.temperature <= 0:
            tok = int(logits.argmax(-1))
            return tok, float(F.log_softmax(logits.float(), dim=-1)[tok])
        if req._gen is None:
            req._gen = torch.Generator().manual_seed(req.seed)
        probs = F.softmax(logits.float().cpu() / req.temperature, dim=-1)
        tok = int(torch.multinomial(probs, 1, generator=req._gen))
        return tok, float(torch.log(probs[tok].clamp_min(1e-30)))

    @torch.no_grad()
    def _prefill(self, req: Request, tokens: list[int], cached: int):
        m, cache = self.model, self.cache

        def run():
            past = cache.gather_prefix(req.id, cached) if cached else None
            idx = torch.tensor([tokens[cached:]], dtype=torch.long, device=self.device)
            logits, presents = m.forward_cached(idx, past)
            slots = cache.slots(req.id, cached, len(tokens))
            for i, (k, v) in enumerate(presents):
                cache.write(i, slots, k[0, :, cached:].transpose(0, 1), v[0, :, cached:].transpose(0, 1))
            cache.set_length(req.id, len(tokens))
            cache.register(req.id, tokens)
            return self._sample(logits[0, -1], req)

        return self._timed("prefill", len(tokens) - cached, run)

    @torch.no_grad()
    def _decode(self, reqs: list[Request]):
        m, cache, bs = self.model, self.cache, self.cfg.block_size
        B = len(reqs)

        def run():
            pos = torch.tensor([cache.length(r.id) for r in reqs], dtype=torch.long, device=self.device)
            toks = torch.tensor([[r.output[-1]] for r in reqs], dtype=torch.long, device=self.device)
            new_slots = torch.tensor([cache.slot(r.id, cache.length(r.id)) for r in reqs], device=self.device)
            maxlen = int(pos.max()) + 1
            nblk = -(-maxlen // bs)
            table = torch.zeros(B, nblk, dtype=torch.long)
            for i, r in enumerate(reqs):
                blocks = cache.seqs[r.id].blocks[:nblk]
                table[i, : len(blocks)] = torch.tensor(blocks)
            j = torch.arange(maxlen)
            slot_idx = (table[:, j // bs] * bs + (j % bs)).to(self.device)  # (B, maxlen)
            mask = (torch.arange(maxlen, device=self.device)[None, :] <= pos[:, None])[:, None, None, :]
            x = m.tok_emb(toks) + m.pos_emb(pos[:, None])  # (B, 1, C)
            C = x.size(-1)
            H = m.config.n_head
            for i, block in enumerate(m.blocks):
                a = block.attn
                q, k, v = a.qkv_proj(block.ln1(x)).split(C, dim=2)
                q, k, v = (t.view(B, 1, H, C // H) for t in (q, k, v))
                cache.write(i, new_slots, k[:, 0], v[:, 0])
                K = cache.k[i][slot_idx].transpose(1, 2)  # (B, H, maxlen, hd)
                V = cache.v[i][slot_idx].transpose(1, 2)
                y = F.scaled_dot_product_attention(q.transpose(1, 2), K, V, attn_mask=mask)
                x = x + a.out_proj(y.transpose(1, 2).reshape(B, 1, C))
                x = x + block.mlp(block.ln2(x))
            logits = m.head(m.ln_f(x))[:, 0]
            out = []
            for r, row in zip(reqs, logits):
                cache.set_length(r.id, cache.length(r.id) + 1)
                out.append(self._sample(row, r))
            # offer blocks that just filled up to the prefix index (needs the token list incl. this step's input)
            for r in reqs:
                cache.register(r.id, r.prompt + r.output)
            return out

        return self._timed("decode", B, run)
