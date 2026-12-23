"""Latency / throughput summaries for a finished run."""

from __future__ import annotations


def percentile(values, q: float) -> float | None:
    """Linear-interpolation percentile (q in [0, 100]); None for an empty list."""
    xs = sorted(values)
    if not xs:
        return None
    pos = (len(xs) - 1) * q / 100.0
    lo = int(pos)
    hi = min(lo + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (pos - lo)


def summarize(requests, makespan: float | None = None) -> dict:
    """Metrics in the engine's time unit (seconds).

    * TTFT  - arrival to first token (queueing + prefill)
    * ITL   - gap between consecutive tokens of one request, pooled over all requests; a request
              that was preempted shows the stall as one long gap, which is what its user sees
    * TPOT  - (finish - first token) / (tokens - 1), per request
    * e2e   - arrival to last token
    """
    done = [r for r in requests if r.status == "finished"]
    ttft = [r.first_token_time - r.arrival for r in done]
    e2e = [r.finish_time - r.arrival for r in done]
    itl = [b - a for r in done for a, b in zip(r.token_times, r.token_times[1:])]
    tpot = [(r.finish_time - r.first_token_time) / (len(r.output) - 1) for r in done if len(r.output) > 1]
    tokens = sum(len(r.output) for r in done)
    if makespan is None and done:
        makespan = max(r.finish_time for r in done) - min(r.arrival for r in requests)
    p = lambda xs, q: percentile(xs, q)  # noqa: E731
    return {
        "requests": len(requests), "finished": len(done),
        "rejected": sum(r.status == "rejected" for r in requests),
        "output_tokens": tokens, "makespan_s": makespan,
        "throughput_tok_s": tokens / makespan if makespan else None,
        "ttft_p50": p(ttft, 50), "ttft_p95": p(ttft, 95), "ttft_p99": p(ttft, 99),
        "itl_p50": p(itl, 50), "itl_p99": p(itl, 99),
        "tpot_p50": p(tpot, 50), "tpot_p99": p(tpot, 99),
        "e2e_p50": p(e2e, 50), "e2e_p99": p(e2e, 99),
        "preemptions": sum(r.preemptions for r in requests),
    }
