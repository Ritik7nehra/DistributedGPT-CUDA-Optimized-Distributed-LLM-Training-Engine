"""Equivalence tests: the claims in the README, checked numerically (CPU / Gloo)."""

import copy

import pytest
import torch

from dgpt_dist.verify_equivalence import check_equivalence
from engine import autocast_context, evaluate, make_grad_scaler, train_step
from model import GPT, GPTConfig


def tiny():
    torch.manual_seed(0)
    return GPT(GPTConfig(vocab_size=32, block_size=8, n_layer=2, n_head=2, n_embd=16, dropout=0.0))


def test_gradient_accumulation_equals_one_big_batch():
    x = torch.randint(0, 32, (8, 8))
    y = torch.randint(0, 32, (8, 8))
    a, b = tiny(), tiny()
    b.load_state_dict(copy.deepcopy(a.state_dict()))
    oa = torch.optim.SGD(a.parameters(), lr=0.1)
    ob = torch.optim.SGD(b.parameters(), lr=0.1)
    la, _ = train_step(a, oa, [(x, y)], grad_clip=1e9, device="cpu")
    lb, _ = train_step(b, ob, [(x[:2], y[:2]), (x[2:4], y[2:4]), (x[4:6], y[4:6]), (x[6:], y[6:])],
                       grad_clip=1e9, device="cpu")
    assert torch.allclose(la, lb, atol=1e-6)
    for pa, pb in zip(a.parameters(), b.parameters()):
        assert torch.allclose(pa, pb, atol=1e-6)


def test_grad_clip_bounds_the_norm():
    m = tiny()
    opt = torch.optim.SGD(m.parameters(), lr=0.0)
    x = torch.randint(0, 32, (4, 8))
    _, gn = train_step(m, opt, [(x, x)], grad_clip=0.01, device="cpu")
    clipped = torch.nn.utils.get_total_norm([p.grad for p in m.parameters()])
    assert gn > 0.01 and clipped <= 0.01 + 1e-6


def test_amp_policy_and_scaler():
    from engine import amp_supported

    assert make_grad_scaler("cpu", True, torch.float16) is None
    assert make_grad_scaler("cuda", True, torch.bfloat16) is None  # bf16 needs no loss scaling
    assert amp_supported("cuda") and not amp_supported("cpu")
    with autocast_context("cpu", True):  # no-op on CPU: measured ~1000x slower there
        assert torch.is_autocast_enabled("cpu") is False


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs Apple GPU")
def test_mps_bf16_autocast_trains_like_fp32():
    torch.manual_seed(0)
    x = torch.randint(0, 32, (8, 8), device="mps")
    out = {}
    for amp in (False, True):
        torch.manual_seed(0)
        m = tiny().to("mps")
        opt = torch.optim.AdamW(m.parameters(), lr=3e-3)
        for _ in range(30):
            loss, _ = train_step(m, opt, [(x, torch.roll(x, -1, 1))], 1.0, "mps", amp=amp)
        out[amp] = loss.item()
    assert out[True] < 3.2 and abs(out[True] - out[False]) < 0.3, out


def test_evaluate_is_deterministic_and_restores_mode():
    from dataset import TextDataset

    ds = TextDataset(torch.randint(0, 32, (500,)), 8)
    m = tiny()
    m.train()
    a = evaluate(m, ds, "cpu", 4, 5)
    b = evaluate(m, ds, "cpu", 4, 5)
    assert a == b and m.training


@pytest.mark.slow
@pytest.mark.parametrize("world,accum", [(2, 1), (2, 2), (4, 1)])
def test_ddp_matches_single_process(world, accum):
    r = check_equivalence(world=world, accum=accum, strategy="ddp", backend="gloo")
    assert r["passed"], r


@pytest.mark.slow
@pytest.mark.parametrize("accum", [1, 2])
def test_fsdp_matches_single_process(accum):
    r = check_equivalence(world=2, accum=accum, strategy="fsdp", backend="gloo")
    assert r["passed"], r


# --- precision choice per GPU (first T4 run: bf16 was 1.8x slower than fp32, fp16 was 5x faster) ---
@pytest.mark.parametrize("native, strategy, want_dtype, want_note", [
    (True, "single", torch.bfloat16, False),    # Ampere+: bf16 stays
    (False, "single", torch.float16, True),     # T4: fp16 + loss scaling
    (False, "ddp", torch.float16, True),
    (False, "fsdp", None, True),                # fp16 + sharded grad scaling unverified -> fp32
])
def test_resolve_amp_dtype_on_cuda(monkeypatch, native, strategy, want_dtype, want_note):
    import engine

    monkeypatch.setattr(engine, "cuda_bf16_native", lambda: native)
    dtype, note = engine.resolve_amp_dtype("cuda", torch.bfloat16, strategy)
    assert dtype == want_dtype
    assert bool(note) == want_note


def test_resolve_amp_dtype_leaves_other_devices_and_explicit_fp16_alone(monkeypatch):
    import engine

    monkeypatch.setattr(engine, "cuda_bf16_native", lambda: False)
    assert engine.resolve_amp_dtype("mps", torch.bfloat16) == (torch.bfloat16, None)
    assert engine.resolve_amp_dtype("cpu", torch.bfloat16) == (torch.bfloat16, None)
    assert engine.resolve_amp_dtype("cuda", torch.float16) == (torch.float16, None)
    # fp16 on CUDA is the case that needs a GradScaler; bf16 is not
    assert engine.make_grad_scaler("cuda", True, torch.bfloat16) is None


def test_shutdown_waits_for_peers_only_after_a_clean_run(monkeypatch):
    """Orderly teardown: peers meet at a barrier before the group is destroyed after a clean run.

    This makes teardown orderly, it does not make it crash-proof: CI still saw `terminate called
    without an active exception` (SIGABRT) in a rank after this barrier existed, which is why the
    launchers use `parallel.worker_scope` / `spawn_workers` (see tests/test_parallel_workers.py)."""
    import parallel

    def run(clean):
        calls = []
        monkeypatch.setattr(parallel.dist, "is_initialized", lambda: True)
        monkeypatch.setattr(parallel.dist, "barrier", lambda *a, **k: calls.append("barrier"))
        monkeypatch.setattr(parallel.dist, "destroy_process_group", lambda *a, **k: calls.append("destroy"))
        parallel.shutdown(parallel.DistCtx(rank=1, world=2, strategy="ddp"), clean)
        return calls

    assert run(True) == ["barrier", "destroy"]
    assert run(False) == ["destroy"]  # a crashed peer would never reach the barrier
    # single-process runs never touch the process group
    monkeypatch.setattr(parallel.dist, "is_initialized", lambda: pytest.fail("must not be called"))
    parallel.shutdown(parallel.DistCtx(), True)
