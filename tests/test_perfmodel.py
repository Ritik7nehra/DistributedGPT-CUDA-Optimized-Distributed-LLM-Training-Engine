"""Alpha-beta fitting, step-time bounds and memory accounting."""

import random

import pytest

from dgpt_perf.commmodel import AlphaBeta, fit_alpha_beta, log_sizes, ring_allgather_time, ring_allreduce_time
from model import GPT, GPTConfig
from dgpt_perf.stepmodel import (
    BUCKET_BYTES, activation_bytes, ddp_comm_time, ddp_persistent_bytes, fsdp_collective_count, fsdp_comm_time,
    fsdp_persistent_bytes, judge, model_shape, persistent_bytes, predict_ddp_step, predict_fsdp_step,
)

CFG = GPTConfig(vocab_size=96, block_size=32, n_layer=3, n_head=2, n_embd=48, dropout=0.0)


def test_fit_recovers_exact_parameters():
    sizes = log_sizes(1 << 10, 1 << 24)
    fit = fit_alpha_beta(sizes, [30e-6 + s / 2e9 for s in sizes])
    assert fit.alpha == pytest.approx(30e-6, rel=1e-9) and fit.beta == pytest.approx(2e9, rel=1e-9)
    assert fit.max_rel_err < 1e-9
    assert fit.time(1 << 20) == pytest.approx(30e-6 + (1 << 20) / 2e9)


def test_fit_is_accurate_for_small_messages_not_just_large_ones():
    rng = random.Random(0)
    sizes = log_sizes(1 << 10, 1 << 26)
    times = [(50e-6 + s / 5e9) * (1 + rng.uniform(-0.05, 0.05)) for s in sizes]
    fit = fit_alpha_beta(sizes, times)
    assert 35e-6 < fit.alpha < 70e-6 and 4e9 < fit.beta < 6e9
    assert abs(fit.time(sizes[0]) - times[0]) / times[0] < 0.15  # a 1 KiB message is predicted well too


def test_fit_clamps_negative_latency_and_rejects_bad_input():
    fit = fit_alpha_beta([1e3, 1e6, 1e9], [0.5e-6, 1e-3, 1.0])  # first point is faster than a line through the others
    assert fit.alpha >= 0 and fit.beta > 0
    with pytest.raises(ValueError):
        fit_alpha_beta([1, 2], [1.0])
    with pytest.raises(ValueError):
        fit_alpha_beta([5, 5, 5], [1.0, 1.1, 1.2])
    with pytest.raises(ValueError):
        fit_alpha_beta([1, 1e6], [1.0, 0.5])  # time shrinks with size: no bandwidth
    with pytest.raises(ValueError):
        fit_alpha_beta([1, 2], [0.0, 1.0])


def test_ring_formulas():
    assert ring_allreduce_time(1e6, 1, 1e-5, 1e9) == 0.0 == ring_allgather_time(1e6, 1, 1e-5, 1e9)
    # all-reduce moves twice the data of an all-gather and takes twice the steps
    assert ring_allreduce_time(8e6, 4, 1e-5, 1e9) == pytest.approx(2 * ring_allgather_time(8e6, 4, 1e-5, 1e9))
    assert ring_allreduce_time(8e6, 2, 0, 1e9) == pytest.approx(8e6 / 1e9)  # p=2: one full pass of the data


def test_log_sizes_are_sorted_unique_multiples_of_four():
    s = log_sizes(1 << 10, 1 << 20, per_octave=2)
    assert s == sorted(set(s)) and all(x % 4 == 0 for x in s) and s[0] == 1024 and s[-1] <= 1 << 20


def test_model_shape_matches_the_real_module():
    shape = model_shape(CFG)
    real = GPT(CFG)
    assert shape.total == sum(p.numel() for p in real.parameters())
    assert shape.per_block * CFG.n_layer + shape.root == shape.total
    assert shape.per_block == sum(p.numel() for p in real.blocks[0].parameters())


def test_comm_time_is_additive_in_buckets_and_collectives():
    shape = model_shape(CFG)
    ar = AlphaBeta(alpha=1e-4, beta=1e9, max_rel_err=0, mean_rel_err=0, n_points=2)
    assert ddp_comm_time(shape, ar) == pytest.approx(ar.time(shape.total_bytes))  # one bucket
    big = model_shape(GPTConfig(vocab_size=96, block_size=64, n_layer=12, n_head=12, n_embd=768, dropout=0.0))
    assert big.total_bytes > 2 * BUCKET_BYTES
    assert ddp_comm_time(big, ar) > ar.time(big.total_bytes)  # extra buckets pay extra latency
    ag = rs = AlphaBeta(2e-5, 2e9, 0, 0, 2)
    assert fsdp_collective_count(shape) == 3 * CFG.n_layer + 2
    assert fsdp_comm_time(shape, ag, rs) > CFG.n_layer * 3 * 2e-5  # at least the latency of every collective


def test_bounds_are_ordered_and_judged_correctly():
    d = predict_ddp_step(t_compute=0.100, comm=0.030)
    assert d["lower"] == pytest.approx(0.100) and d["upper"] == pytest.approx(0.130)  # comm fully hidden behind backward
    d2 = predict_ddp_step(0.030, 0.100)
    assert d2["lower"] == pytest.approx(0.030 + 0.100 - 0.020) and d2["upper"] == pytest.approx(0.130)
    f = predict_fsdp_step(0.100, 0.030)
    assert f["lower"] == pytest.approx(0.100) and f["upper"] == pytest.approx(0.130)
    assert predict_fsdp_step(0.01, 0.05)["lower"] == pytest.approx(0.05)
    assert judge(0.115, f)["where"] == "inside" and judge(0.115, f)["error_vs_bounds"] == 0
    hi, lo = judge(0.2, f), judge(0.05, f)
    assert hi["where"] == "above upper bound" and hi["error_vs_bounds"] == pytest.approx(0.07 / 0.2)
    assert lo["where"] == "below lower bound" and lo["error_vs_bounds"] == pytest.approx(0.05 / 0.05)


def test_fsdp_persistent_memory_matches_real_chunking_and_exceeds_the_naive_figure():
    shape = model_shape(CFG)
    assert ddp_persistent_bytes(shape) == 16 * shape.total
    for world in (1, 2, 3, 4):
        # sum over ranks of the sharded parameters is exactly the whole model (nothing lost or duplicated)
        per_rank = [fsdp_persistent_bytes(shape, world, r) // 16 for r in range(world)]
        assert sum(per_rank) == shape.total
        real = [sum(c.numel() for p in GPT(CFG).parameters() for c in [list(p.chunk(world, 0))[r]] if r < len(p.chunk(world, 0)))
                for r in range(world)]
        assert per_rank == real, (world, per_rank, real)
    assert fsdp_persistent_bytes(shape, 4, 0) >= fsdp_persistent_bytes(shape, 4, padded=False)  # rank 0 holds the largest shard
    assert persistent_bytes(10) == 160


def test_activation_model_scales_as_expected():
    base = activation_bytes(CFG, batch=4)
    assert activation_bytes(CFG, batch=8) == pytest.approx(2 * base, rel=1e-9)  # linear in batch
    assert activation_bytes(CFG, 4, checkpointed=True) < base  # checkpointing keeps less
    assert activation_bytes(CFG, 4, fused_attention=False) > base  # explicit scores cost s^2 memory
    deeper = GPTConfig(vocab_size=96, block_size=32, n_layer=6, n_head=2, n_embd=48, dropout=0.0)
    assert activation_bytes(deeper, 4) > base


# ----------------------------------------------------------------------------- real processes (Gloo on CPU)
@pytest.mark.slow
def test_perfmodel_benchmark_quick_run_is_internally_consistent():
    """Runs real collectives and real DDP/FSDP steps. Timing-dependent numbers are only checked for sanity;
    the memory accounting is exact and is asserted exactly."""
    import os
    import sys

    sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
    from benchmarks import perfmodel_bench

    out = perfmodel_bench.run(quick=True)
    for key in ("comm_fit", "comm_holdout", "step_time", "ordering", "memory"):
        assert out[key]["status"] == "ok" and out[key]["rows"]
    ops = {row[2] for row in out["comm_fit"]["rows"]}
    assert ops == {"all_reduce", "all_gather", "reduce_scatter"}
    assert all(row[3] > 0 and row[4] > 0 for row in out["comm_fit"]["rows"])  # positive latency and bandwidth
    for row in out["step_time"]["rows"]:
        lower, upper, measured = row[8], row[9], row[10]
        assert 0 < lower <= upper and measured > 0 and row[11] in ("inside", "below lower bound", "above upper bound")
    for row in out["memory"]["rows"]:
        assert row[5] == 0.0, row  # model error on weights + grads + optimizer bytes: exactly zero
    ddp, fsdp = (r for r in out["memory"]["rows"] if r[2] == 2)
    assert fsdp[3] == pytest.approx(ddp[3] / 2, rel=1e-3)  # FSDP over 2 ranks holds half the persistent state
