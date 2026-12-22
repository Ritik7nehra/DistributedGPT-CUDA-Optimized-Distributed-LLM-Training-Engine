"""The roofline model: exact parameter counts, monotonic costs, and the bound it reports."""

import pytest
import torch

from model import GPT, GPTConfig
from roofline import SPECS, Spec, decode_step_cost, find_spec, param_counts, step_floor


def cfg(**kw):
    d = dict(vocab_size=96, block_size=64, n_layer=3, n_head=4, n_embd=64, dropout=0.0)
    d.update(kw)
    return GPTConfig(**d)


@pytest.mark.parametrize("kw", [{}, {"norm": "rmsnorm"}, {"bias": False}, {"tie_weights": True}])
def test_param_counts_match_the_real_model(kw):
    c = cfg(**kw)
    assert sum(param_counts(c).values()) == sum(p.numel() for p in GPT(c).parameters()) + (
        c.vocab_size * c.n_embd if c.tie_weights else 0)  # a tied matrix is one Parameter but two entries here


def test_cost_grows_with_context_and_batch_but_weights_do_not():
    a, b = decode_step_cost(cfg(), 1, 10), decode_step_cost(cfg(), 1, 50)
    assert b.kv_read_bytes == 5 * a.kv_read_bytes and b.weight_bytes == a.weight_bytes
    assert b.flops > a.flops
    c = decode_step_cost(cfg(), 8, 10)
    assert c.kv_read_bytes == 8 * a.kv_read_bytes and c.flops > a.flops


def test_kv_bytes_formula():
    c = cfg()
    cost = decode_step_cost(c, batch=2, ctx=10, dtype_bytes=4)
    assert cost.kv_read_bytes == 2 * c.n_layer * 2 * 10 * c.n_embd * 4  # K and V, every layer, every sequence


def test_decode_is_memory_bound_and_floor_matches_bytes_over_bandwidth():
    spec = SPECS["T4"]
    f = step_floor(decode_step_cost(cfg(), 1, 32), spec)
    assert f["bound"] == "memory" and f["floor_ms"] == f["mem_ms"]
    assert f["intensity"] < f["ridge"]
    cost = decode_step_cost(cfg(), 1, 32)
    assert f["mem_ms"] == pytest.approx(cost.bytes / 320e9 * 1e3)


def test_a_huge_batch_flips_the_bound_to_compute():
    spec = Spec("toy", bandwidth_gbps=1000.0, tflops_fp32=1.0, tflops_fp16=2.0)  # ridge: 1 FLOP/byte
    f = step_floor(decode_step_cost(cfg(), 4096, 8), spec)
    assert f["bound"] == "compute" and f["floor_ms"] == f["flop_ms"]


def test_find_spec_matches_by_substring_and_returns_none_for_unknown():
    assert find_spec("Tesla T4").name == "Tesla T4"
    assert find_spec("NVIDIA A100-SXM4-40GB") is None and find_spec(None) is None
