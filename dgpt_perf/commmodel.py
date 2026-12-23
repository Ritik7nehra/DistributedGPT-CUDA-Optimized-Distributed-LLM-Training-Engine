"""Latency-plus-bandwidth (alpha-beta) model of a collective, fitted to microbenchmarks.

    time(n bytes) = alpha + n / beta

alpha is the fixed cost of one collective (kernel launch / socket round trips / ring start-up);
beta is the *effective* bandwidth in bytes per second. For a ring all-reduce over ``p`` ranks the
textbook cost is ``2(p-1) alpha_link + 2(p-1)/p * n / beta_link``; with the world size fixed those
factors are constants, so fitting ``alpha`` and ``beta`` per (collective, world size) captures them
without assuming the algorithm. ``ring_allreduce_time`` is kept for reference and for sanity checks.

The fit minimises *relative* error (each point weighted by 1/time^2). Ordinary least squares would
be dominated by the largest messages and say nothing about small ones, and small messages are
exactly what FSDP issues in volume.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class AlphaBeta:
    alpha: float  # seconds
    beta: float  # bytes / second
    max_rel_err: float  # worst |model - measured| / measured over the fitted points
    mean_rel_err: float
    n_points: int

    def time(self, nbytes: float) -> float:
        return self.alpha + nbytes / self.beta

    def to_dict(self) -> dict:
        return {"alpha_us": self.alpha * 1e6, "beta_gb_s": self.beta / 1e9, "max_rel_err": self.max_rel_err,
                "mean_rel_err": self.mean_rel_err, "n_points": self.n_points}


def fit_alpha_beta(sizes: list[float], times: list[float]) -> AlphaBeta:
    """Weighted least squares for ``time = alpha + size / beta`` with alpha >= 0 and beta > 0."""
    if len(sizes) != len(times) or len(sizes) < 2:
        raise ValueError("need at least two (size, time) points")
    if any(t <= 0 for t in times) or any(s < 0 for s in sizes):
        raise ValueError("times must be positive and sizes non-negative")
    if len(set(sizes)) < 2:
        raise ValueError("need at least two different sizes")
    w = [1.0 / (t * t) for t in times]
    sw = sum(w)
    sx = sum(wi * s for wi, s in zip(w, sizes))
    sy = sum(wi * t for wi, t in zip(w, times))
    sxx = sum(wi * s * s for wi, s in zip(w, sizes))
    sxy = sum(wi * s * t for wi, s, t in zip(w, sizes, times))
    denom = sw * sxx - sx * sx
    slope = (sw * sxy - sx * sy) / denom
    alpha = (sy - slope * sx) / sw
    if alpha < 0:  # latency cannot be negative: refit through the origin
        alpha = 0.0
        slope = sxy / sxx
    if slope <= 0:
        raise ValueError("fitted bandwidth is not positive: the data do not grow with message size")
    beta = 1.0 / slope
    errs = [abs(alpha + s / beta - t) / t for s, t in zip(sizes, times)]
    return AlphaBeta(alpha, beta, max(errs), sum(errs) / len(errs), len(sizes))


def ring_allreduce_time(nbytes: float, world: int, alpha_link: float, beta_link: float) -> float:
    """Textbook ring all-reduce: reduce-scatter + all-gather, ``2(p-1)`` steps of ``n/p`` bytes each."""
    if world <= 1:
        return 0.0
    return 2 * (world - 1) * alpha_link + 2 * (world - 1) / world * nbytes / beta_link


def ring_allgather_time(nbytes_out: float, world: int, alpha_link: float, beta_link: float) -> float:
    """Ring all-gather (or reduce-scatter) producing/consuming ``nbytes_out`` in total."""
    if world <= 1:
        return 0.0
    return (world - 1) * alpha_link + (world - 1) / world * nbytes_out / beta_link


def log_sizes(lo: int = 1 << 10, hi: int = 1 << 26, per_octave: int = 1) -> list[int]:
    """Message sizes in bytes, geometrically spaced from ``lo`` to ``hi`` (multiples of 4: float32)."""
    out, x = [], float(lo)
    step = 2.0 ** (1.0 / per_octave)
    while x <= hi * 1.0001:
        out.append(int(x) // 4 * 4)
        x *= step
    return sorted(set(out))
