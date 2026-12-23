"""Synthetic but realistic request streams: Poisson arrivals, heavy-tailed lengths, shared prefixes."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

from .engine import Request


@dataclass
class WorkloadConfig:
    n_requests: int = 64
    rate: float = 20.0  # mean arrivals per second (Poisson process)
    prompt_mean: float = 24.0
    prompt_sigma: float = 0.6  # lognormal shape: larger = heavier tail
    output_mean: float = 24.0
    output_sigma: float = 0.8
    min_len: int = 2
    max_total: int = 128  # prompt + output never exceeds this (the model's context)
    shared_prefix_fraction: float = 0.0  # share of requests that start with one of the system prompts
    n_shared_prefixes: int = 2
    shared_prefix_len: int = 32
    vocab_size: int = 96
    temperature: float = 0.0
    seed: int = 0


def _lognormal(rng: random.Random, mean: float, sigma: float) -> float:
    return rng.lognormvariate(math.log(mean) - sigma * sigma / 2, sigma)  # E[x] == mean


def generate(cfg: WorkloadConfig) -> list[Request]:
    """Deterministic for a given config: same seed, same requests."""
    rng = random.Random(cfg.seed)
    prefix_rng = random.Random(cfg.seed + 7919)
    prefixes = [[prefix_rng.randrange(cfg.vocab_size) for _ in range(cfg.shared_prefix_len)]
                for _ in range(cfg.n_shared_prefixes)]
    t, out = 0.0, []
    for i in range(cfg.n_requests):
        t += rng.expovariate(cfg.rate)
        plen = max(cfg.min_len, int(_lognormal(rng, cfg.prompt_mean, cfg.prompt_sigma)))
        olen = max(cfg.min_len, int(_lognormal(rng, cfg.output_mean, cfg.output_sigma)))
        prompt: list[int] = []
        if prefixes and rng.random() < cfg.shared_prefix_fraction:
            prompt = list(rng.choice(prefixes))
            plen = max(plen, len(prompt) + 1)  # a unique suffix always follows the shared prefix
        plen = min(plen, cfg.max_total - cfg.min_len)
        prompt = prompt[:plen] + [rng.randrange(cfg.vocab_size) for _ in range(plen - len(prompt[:plen]))]
        olen = min(olen, cfg.max_total - len(prompt))
        out.append(Request(i, prompt, max(1, olen), arrival=t, temperature=cfg.temperature, seed=cfg.seed + i))
    return out
