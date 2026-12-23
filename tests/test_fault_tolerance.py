"""Failure injection, detection, restart-from-checkpoint and straggler telemetry."""

import os
import shutil

import pytest
import torch

from dgpt_ft import ckpt
from dgpt_ft.faults import Fault, active_faults
from dgpt_ft.straggler import StragglerDetector, detect_stragglers
from dgpt_ft.supervisor import Supervisor, describe_exit
from dgpt_ft.worker import FTConfig, batch_for, diagnose_hang, make_corpus, read_heartbeats
from model import GPT, GPTConfig

# ----------------------------------------------------------------------------- faults
def test_faults_validate_and_fire_only_where_they_say():
    with pytest.raises(ValueError):
        Fault("explode", 0, 1)
    with pytest.raises(ValueError):
        Fault("slow", 0, 1)  # no seconds
    kill = Fault("kill", rank=1, step=5)
    assert active_faults([kill], 1, 5, 0, "begin") == [kill]
    assert not active_faults([kill], 0, 5, 0, "begin")          # another rank
    assert not active_faults([kill], 1, 4, 0, "begin")          # another step
    assert not active_faults([kill], 1, 5, 1, "begin")          # the restarted attempt is clean
    assert not active_faults([kill], 1, 5, 0, "forward")        # another phase
    slow = Fault("slow", 1, 3, until_step=6, seconds=0.1)
    assert [bool(active_faults([slow], 1, s, 0, "forward")) for s in (2, 3, 6, 7)] == [False, True, True, False]
    assert Fault.from_dict(slow.to_dict()) == slow
    assert Fault("hang", 0, 1).phase == "after_forward" and Fault("kill_in_checkpoint", 0, 1).phase == "checkpoint"


# ----------------------------------------------------------------------------- straggler detection
def steady(n, world=3, base=0.010):
    return [[base * (1 + 0.05 * ((s + r) % 3 - 1)) for r in range(world)] for s in range(n)]


def test_normal_jitter_raises_no_alarm():
    assert detect_stragglers(steady(200)) == []


def test_a_slow_rank_is_flagged_after_consecutive_steps_and_recovery_is_reported():
    hist = steady(30)
    for s in range(10, 20):
        hist[s][2] *= 4
    ev = detect_stragglers(hist, threshold=1.5, consecutive=3)
    assert [(e.kind, e.rank, e.step) for e in ev] == [("straggler", 2, 12), ("recovered", 2, 22)]
    assert ev[0].ratio == pytest.approx(4 * 0.01 / 0.01, rel=0.2)


def test_a_one_step_spike_is_not_a_straggler_and_two_ranks_work():
    hist = steady(20)
    hist[8][1] *= 10
    assert detect_stragglers(hist, consecutive=3) == []
    two = [[0.01, 0.01] for _ in range(10)] + [[0.01, 0.05] for _ in range(10)]
    assert [(e.kind, e.rank) for e in detect_stragglers(two)] == [("straggler", 1)]  # judged against "the other one"


def test_tiny_absolute_differences_are_ignored():
    hist = [[0.0001, 0.0004] for _ in range(20)]  # 4x slower but 0.3 ms: below min_excess_s
    assert detect_stragglers(hist, min_excess_s=0.002) == []
    assert detect_stragglers(hist, min_excess_s=0.0001)  # and flagged once the floor is lowered


def test_detector_input_validation():
    with pytest.raises(ValueError):
        StragglerDetector(1)
    with pytest.raises(ValueError):
        StragglerDetector(2, threshold=1.0)
    with pytest.raises(ValueError):
        StragglerDetector(2).update(0, [0.1])
    assert detect_stragglers([]) == []


# ----------------------------------------------------------------------------- hang diagnosis and heartbeats
def test_hang_diagnosis_names_the_rank_that_never_reached_the_collective():
    beats = {0: {"step": 7, "phase": "backward_start"}, 1: {"step": 7, "phase": "forward_done"}, 2: {"step": 7, "phase": "backward_start"}}
    assert diagnose_hang(beats, 3) == [1]
    assert diagnose_hang({0: {"step": 7, "phase": "backward_start"}, 1: {"step": 6, "phase": "step_done"}}, 2) == [1]  # behind a step
    assert diagnose_hang({r: {"step": 3, "phase": "backward_start"} for r in range(3)}, 3) == []  # all in the collective: unknown
    assert diagnose_hang({0: {"step": 1, "phase": "begin"}}, 2) == [1]  # a rank that never reported is the least advanced


def test_old_attempts_heartbeats_are_ignored(tmp_path):
    os.makedirs(tmp_path / "hb")
    (tmp_path / "hb" / "rank0.json").write_text('{"attempt": 0, "step": 3, "phase": "begin", "t": 1.0}')
    (tmp_path / "hb" / "rank1.json").write_text("{not json")  # half-written by a killed process
    assert read_heartbeats(str(tmp_path), 2, attempt=0) == {0: {"attempt": 0, "step": 3, "phase": "begin", "t": 1.0}}
    assert read_heartbeats(str(tmp_path), 2, attempt=1) == {}


def test_exit_descriptions():
    assert describe_exit(-9) == "killed by SIGKILL" and describe_exit(1) == "exit code 1" and describe_exit(None) == "running"


# ----------------------------------------------------------------------------- deterministic data
def test_batches_are_a_pure_function_of_step_and_rank():
    corpus = make_corpus(32, 4000, seed=3)
    a = batch_for(corpus, 5, 1, 0, 4, 16)
    b = batch_for(corpus, 5, 1, 0, 4, 16)
    assert all(torch.equal(x, y) for x, y in zip(a, b))
    assert not torch.equal(a[0], batch_for(corpus, 6, 1, 0, 4, 16)[0])  # another step
    assert not torch.equal(a[0], batch_for(corpus, 5, 0, 0, 4, 16)[0])  # another rank
    x, y = a
    assert torch.equal(x[:, 1:], y[:, :-1])  # targets are the inputs shifted by one
    assert make_corpus(32, 100, 3).tolist() == make_corpus(32, 100, 3).tolist()


# ----------------------------------------------------------------------------- atomic checkpoints
def tiny_model():
    cfg = GPTConfig(vocab_size=32, block_size=16, n_layer=1, n_head=2, n_embd=16, dropout=0.0)
    torch.manual_seed(0)
    m = GPT(cfg)
    return cfg, m, torch.optim.AdamW(m.parameters(), lr=1e-2)


def train_a_bit(m, opt, steps=2):
    for _ in range(steps):
        x = torch.randint(0, 32, (2, 16))
        _, loss = m(x, x)
        opt.zero_grad()
        loss.backward()
        opt.step()


def test_checkpoint_round_trip_restores_weights_and_optimizer(tmp_path):
    cfg, m, opt = tiny_model()
    train_a_bit(m, opt)
    ckpt.save_atomic(str(tmp_path), 4, m, opt, cfg)
    _, m2, opt2 = tiny_model()
    assert ckpt.restore(str(tmp_path), m2, opt2) == 5  # resume at the step after the saved one
    assert all(torch.equal(a, b) for a, b in zip(m.parameters(), m2.parameters()))
    s1, s2 = opt.state_dict()["state"], opt2.state_dict()["state"]
    assert all(torch.equal(s1[k]["exp_avg"], s2[k]["exp_avg"]) for k in s1)


def test_a_crash_between_the_two_checkpoint_files_leaves_the_previous_checkpoint_intact(tmp_path):
    cfg, m, opt = tiny_model()
    train_a_bit(m, opt)
    ckpt.save_atomic(str(tmp_path), 4, m, opt, cfg)
    train_a_bit(m, opt)

    def crash():
        raise KeyboardInterrupt("killed mid-save")

    with pytest.raises(KeyboardInterrupt):
        ckpt.save_atomic(str(tmp_path), 9, m, opt, cfg, between_files=crash)
    assert ckpt.latest(str(tmp_path))[0] == 4  # step 9 never became visible
    _, m2, opt2 = tiny_model()
    assert ckpt.restore(str(tmp_path), m2, opt2) == 5


def test_no_checkpoint_means_start_from_scratch_and_old_ones_are_pruned(tmp_path):
    cfg, m, opt = tiny_model()
    assert ckpt.latest(str(tmp_path)) is None and ckpt.restore(str(tmp_path), m, opt) == 0
    for step in (1, 2, 3, 4):
        ckpt.save_atomic(str(tmp_path), step, m, opt, cfg, keep=2)
    kept = sorted(os.listdir(tmp_path / "ckpt"))
    assert kept == ["LATEST", "step-000003", "step-000004"]
    shutil.rmtree(tmp_path / "ckpt" / "step-000004")  # pointer to a vanished directory is treated as no checkpoint
    assert ckpt.latest(str(tmp_path)) is None


# ----------------------------------------------------------------------------- real processes
CFG = FTConfig(world=2, steps=16, ckpt_every=4)


def run(tmp_path, name, faults=(), cfg=CFG, **kw):
    return Supervisor(cfg, str(tmp_path / name), list(faults), **kw).run()


@pytest.fixture(scope="module")
def baseline(tmp_path_factory):
    r = Supervisor(CFG, str(tmp_path_factory.mktemp("base"))).run()
    assert r["completed"] and r["restarts"] == 0 and r["steps_done"] == CFG.steps
    return r


@pytest.mark.slow
def test_baseline_trains_and_raises_no_false_alarm(baseline):
    assert baseline["curve"][-1] < baseline["curve"][0] - 0.5  # it really learns
    assert baseline["straggler_events"] == [] and baseline["recomputed_steps"] == 0


@pytest.mark.slow
@pytest.mark.parametrize("fault, resumed_at", [
    (Fault("kill", rank=1, step=9), 8),                  # last commit covered steps 0..7
    (Fault("exception", rank=0, step=6), 4),
    (Fault("kill_in_checkpoint", rank=0, step=11), 8),   # dies while writing step 11's checkpoint: step 7's is still the newest
])
def test_crashes_restart_from_the_last_checkpoint_and_reproduce_the_uninterrupted_curve(tmp_path, baseline, fault, resumed_at):
    r = run(tmp_path, fault.kind, [fault])
    assert r["completed"] and r["restarts"] == 1
    first = r["attempts"][0]
    assert first["kind"] == "exit" and first["ranks"] == [fault.rank]
    assert first["detect_latency_s"] is not None and first["detect_latency_s"] < 5.0  # an exit is seen at the next poll
    assert first["resumed_at_step"] == resumed_at
    assert r["curve"] == baseline["curve"]  # bit-identical: same weights, same optimizer state, same batches
    assert r["recomputed_steps"] >= 1


@pytest.mark.slow
def test_a_hung_rank_is_found_by_heartbeats_and_named(tmp_path, baseline):
    r = run(tmp_path, "hang", [Fault("hang", rank=1, step=9)], hb_timeout=2.5)
    first = r["attempts"][0]
    assert first["kind"] == "heartbeat_timeout" and first["ranks"] == [1]
    assert 2.0 <= first["detect_latency_s"] < 2.5 + 3.0  # about the heartbeat timeout (the last beat precedes the injection by ms)
    assert r["completed"] and r["curve"] == baseline["curve"]


@pytest.mark.slow
def test_the_collective_timeout_is_a_backstop_when_heartbeats_are_off(tmp_path, baseline):
    cfg = FTConfig(world=2, steps=16, ckpt_every=4, collective_timeout_s=4.0)
    r = run(tmp_path, "backstop", [Fault("hang", rank=1, step=9)], cfg=cfg, hb_timeout=None)
    first = r["attempts"][0]
    assert first["kind"] == "exit" and first["detect_latency_s"] >= 3.0  # the surviving rank gave up after ~the 4 s timeout
    assert r["completed"] and r["curve"] == baseline["curve"]


@pytest.mark.slow
def test_a_straggler_is_flagged_while_training_continues(tmp_path, baseline):
    r = run(tmp_path, "slow", [Fault("slow", rank=1, step=4, until_step=10, seconds=0.05)])
    assert r["completed"] and r["restarts"] == 0 and r["curve"] == baseline["curve"]  # slowness does not change results
    ev = r["straggler_events"]
    assert ev and all(e["rank"] == 1 for e in ev)  # only the slowed rank is ever named
    flagged = next(e for e in ev if e["event"] == "straggler")
    assert 4 + CFG.straggler_consecutive - 1 <= flagged["step"] <= 4 + CFG.straggler_consecutive + 1  # as soon as the evidence suffices
    assert any(e["event"] == "recovered" and e["step"] > 10 for e in ev)  # and it is released after the slowdown ends


@pytest.mark.slow
def test_repeated_failures_are_survived_and_a_failure_budget_is_enforced(tmp_path, baseline):
    r = run(tmp_path, "twice", [Fault("kill", 1, 5), Fault("kill", 0, 13, attempt=1)])
    assert r["completed"] and r["restarts"] == 2 and r["curve"] == baseline["curve"]
    doomed = run(tmp_path, "doomed", [Fault("kill", 1, 2, attempt=0), Fault("kill", 1, 2, attempt=1)], max_restarts=1)
    assert not doomed["completed"] and doomed["restarts"] == 1
