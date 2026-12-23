"""Mini RL post-training: task, loss, batching, weight sync, and the multi-process loop."""

import random

import pytest
import torch

from dgpt_rl import check
from dgpt_rl.loop import RLConfig, assign, run_rl, warm_start
from dgpt_rl.policy import (
    Sample, advantages, collate, learner_update, make_microbatches, rl_loss, sft_pretrain,
)
from dgpt_rl.task import EOS, PAD, Problem, TaskSpec, decode, encode, reward, sft_batch
from dgpt_rl.weights import WeightStore, state_checksum
from dgpt_rl.worker import build_model
from dgpt_serving.engine import Engine, EngineConfig, Request


# ----------------------------------------------------------------------------- task
def test_encoding_round_trip_and_problem_text():
    assert decode(encode("12+7=\n")) == "12+7=\n" and encode("\n") == [EOS]
    p = Problem("add", 37, 25)
    assert decode(p.prompt) == "37+25=" and decode(p.answer) == "62\n" and p.expected_len == 3
    c = Problem("copy", text="4815")
    assert decode(c.prompt) == "4815=" and decode(c.answer) == "4815\n" and c.expected_len == 5


def test_reward_is_exact_and_requires_the_end_token():
    p = Problem("add", 37, 25)
    assert reward(p, encode("62\n")) == 1.0
    assert reward(p, encode("62")) == 0.0  # never stopped
    assert reward(p, encode("61\n")) == 0.0 and reward(p, encode("620\n")) == 0.0 and reward(p, encode("\n")) == 0.0
    assert reward(p, encode("62\n99")) == 1.0  # only what precedes the end token counts
    assert reward(Problem("copy", text="007"), encode("007\n")) == 1.0 and reward(Problem("copy", text="007"), encode("07\n")) == 0.0


def test_task_spec_distributions():
    rng = random.Random(0)
    add = TaskSpec("add", 3)
    probs = [add.sample(rng) for _ in range(500)]
    assert all(0 <= p.a < 1000 and 0 <= p.b < 1000 for p in probs) and max(p.expected_len for p in probs) == 5
    copy = TaskSpec("copy", long_fraction=0.2, short_hi=4, long_lo=12, long_hi=20)
    lens = [len(copy.sample(rng).text) for _ in range(2000)]
    long = [n for n in lens if n >= 12]
    assert 0.15 < len(long) / len(lens) < 0.25 and max(lens) <= 20 and min(lens) >= 1
    assert all(n <= 4 for n in lens if n < 12)  # nothing between the two modes: a genuine heavy tail
    with pytest.raises(ValueError):
        TaskSpec("multiply")


def test_sft_batch_masks_only_the_answer():
    ids, mask = sft_batch(random.Random(1), 16, TaskSpec("add", 2), 32)
    for row, m in zip(ids, mask):
        toks = [t for t in row.tolist() if t != PAD]
        plen = toks.index(encode("=")[0]) + 1
        assert m[:plen].sum() == 0 and m[plen : len(toks)].sum() == len(toks) - plen and m[len(toks):].sum() == 0
        assert toks[-1] == EOS


# ----------------------------------------------------------------------------- dispatch
def test_dispatch_policies_place_every_item_once_and_lpt_balances_better():
    items = list(range(10))
    costs = [20, 1, 20, 1, 1, 1, 1, 1, 1, 1]  # two long rollouts that round-robin puts on the same worker
    for policy in ("round_robin", "length_aware"):
        bins = assign(items, costs, 2, policy)
        assert sorted(x for b in bins for x in b) == items
    load = lambda bins: [sum(costs[i] for i in b) for b in bins]  # noqa: E731
    rr, lpt = load(assign(items, costs, 2, "round_robin")), load(assign(items, costs, 2, "length_aware"))
    assert max(lpt) < max(rr) and max(lpt) - min(lpt) <= 2
    with pytest.raises(ValueError):
        assign(items, costs, 2, "random")


# ----------------------------------------------------------------------------- loss and batching
def tiny():
    class C:
        block_size, n_layer, n_head, n_embd = 32, 2, 2, 32

    torch.manual_seed(0)
    return build_model(C)


def test_advantages_are_zero_mean_per_group():
    assert advantages([1.0, 0.0, 0.0, 1.0]) == [0.5, -0.5, -0.5, 0.5]
    assert sum(advantages([0.3, 0.9, 0.0])) == pytest.approx(0)
    assert advantages([1.0, 1.0]) == [0.0, 0.0]  # nothing to learn from a group that is all right or all wrong


def test_collate_aligns_mask_logprobs_and_advantage_with_next_token_positions():
    s = Sample(ids=[1, 2, 3, 4, 5], plen=2, old_logprobs=[-0.1, -0.2, -0.3], advantage=0.5, reward=1.0)
    t = Sample(ids=[1, 2, 3], plen=2, old_logprobs=[-0.4], advantage=-1.0, reward=0.0)
    ids, mask, old, adv = collate([s, t])
    assert ids.shape == (2, 5) and ids[1, 3:].tolist() == [PAD, PAD]
    assert mask[0].tolist() == [0, 1, 1, 1] and mask[1].tolist() == [0, 1, 0, 0]  # position j predicts token j+1
    assert old[0, 1:].tolist() == pytest.approx([-0.1, -0.2, -0.3]) and old[1, 1] == pytest.approx(-0.4)
    assert adv.flatten().tolist() == [0.5, -1.0]


def test_length_aware_microbatches_pad_less():
    rng = random.Random(0)
    samples = [Sample(list(range(n)), 1, [0.0] * (n - 1), 0.0, 0.0) for n in [rng.choice([3, 4, 20, 21, 22]) for _ in range(64)]]
    waste = lambda chunks: sum(len(c) * max(len(s.ids) for s in c) - sum(len(s.ids) for s in c) for c in chunks)  # noqa: E731
    assert waste(make_microbatches(samples, 8, True)) < waste(make_microbatches(samples, 8, False, random.Random(1))) / 2
    assert sorted(id(s) for c in make_microbatches(samples, 8, False) for s in c) == sorted(id(s) for s in samples)


def on_policy_samples(model, n=24, seed=0):
    return check.make_samples(n_groups=n // 4, group=4, seed=seed, model=model)


def test_the_ratio_is_one_for_on_policy_samples_and_clipping_zeroes_stale_gradients():
    model = tiny()
    samples = on_policy_samples(model)
    loss, st = rl_loss(model, collate(samples), denominator=float(sum(s.completion_len for s in samples)))
    assert st["ratio_mean"] == pytest.approx(1.0, abs=1e-5) and st["clipped"] == 0
    # pretend the behavior policy gave every token a far lower probability: ratio >> 1+eps, so positive-advantage tokens are clipped
    stale = [Sample(s.ids, s.plen, [lp - 3.0 for lp in s.old_logprobs], abs(s.advantage) + 0.1, s.reward) for s in samples]
    model.zero_grad()
    loss2, st2 = rl_loss(model, collate(stale), denominator=100.0)
    loss2.backward()
    assert st2["clipped"] == pytest.approx(1.0) and all(float(p.grad.abs().max()) == 0 for p in model.parameters() if p.grad is not None)


def grads_after(model, samples, **kw):
    opt = torch.optim.SGD(model.parameters(), lr=0.0)  # lr 0: the weights stay put, we only read the gradient
    learner_update(model, opt, samples, grad_clip=1e9, **kw)
    return [p.grad.clone() for p in model.parameters()]


def test_gradient_does_not_depend_on_micro_batching_or_ordering():
    samples = on_policy_samples(tiny(), 24)
    ref = grads_after(tiny(), samples, micro_batch=1000, length_aware=False)
    for kw in (dict(micro_batch=1, length_aware=False), dict(micro_batch=5, length_aware=True), dict(micro_batch=7, length_aware=False)):
        for a, b in zip(ref, grads_after(tiny(), samples, **kw)):
            torch.testing.assert_close(a, b, atol=1e-6, rtol=1e-4)


def test_a_policy_gradient_step_raises_the_probability_of_rewarded_samples():
    model = tiny()
    samples = on_policy_samples(model, 32)
    good = [s for s in samples if s.advantage > 0][:4]
    assert good

    @torch.no_grad()
    def logp(m):
        ids, mask, _, _ = collate(good)
        logits, _ = m(ids[:, :-1])
        return float((torch.log_softmax(logits, -1).gather(2, ids[:, 1:, None])[:, :, 0] * mask).sum())

    before = logp(model)
    opt = torch.optim.SGD(model.parameters(), lr=0.5)
    for _ in range(5):
        learner_update(model, opt, samples, micro_batch=8)
    assert logp(model) > before


@pytest.mark.slow
def test_data_parallel_update_equals_single_process():
    r = check.check_ddp_equivalence(world=2)
    assert r["passed"], r


def test_the_global_token_count_is_required_for_data_parallel_updates():
    samples = on_policy_samples(tiny(), 8)
    opt = torch.optim.SGD(tiny().parameters(), lr=0.1)
    with pytest.raises(ValueError):
        learner_update(tiny(), opt, samples, world=2)  # a rank cannot know the other shards' token counts


def test_warm_start_teaches_the_format_before_rl():
    model = tiny()
    first = sft_pretrain(model, 1, spec=TaskSpec("copy", long_fraction=0), seed=0)
    last = sft_pretrain(model, 120, spec=TaskSpec("copy", long_fraction=0), seed=0)
    assert last < first / 2  # copying short strings is learned quickly


def test_engine_logprobs_make_the_first_update_exactly_on_policy():
    model = tiny()
    eng = Engine(model.eval(), EngineConfig(block_size=8, num_blocks=64, max_num_seqs=16))
    rng = random.Random(3)
    probs = [TaskSpec("add", 2).sample(rng) for _ in range(6)]
    reqs = [Request(i, p.prompt, 8, temperature=1.0, seed=i, eos_id=EOS) for i, p in enumerate(probs)]
    for r in reqs:
        eng.add_request(r)
    while eng.has_work():
        eng.step(0.0)
    samples = [Sample(p.prompt + r.output, len(p.prompt), r.logprobs, 1.0, 0.0) for p, r in zip(probs, reqs)]
    _, st = rl_loss(model, collate(samples), denominator=1.0)
    assert st["ratio_mean"] == pytest.approx(1.0, abs=1e-4)  # paged batched decoding == a full forward pass


# ----------------------------------------------------------------------------- weight store
def _child_reads(store, q):
    model = build_model(type("C", (), dict(block_size=32, n_layer=2, n_head=2, n_embd=32)))
    info = store.fetch(model, -1)
    q.put((info["version"], state_checksum(model)))


@pytest.mark.slow
def test_weight_store_publishes_versions_and_a_second_process_sees_the_same_weights():
    ctx = torch.multiprocessing.get_context("spawn")
    learner = tiny()
    store = WeightStore(ctx, learner.state_dict())
    assert store.current_version() == 0 and store.nbytes == sum(p.numel() * 4 for p in learner.parameters())
    with torch.no_grad():
        for p in learner.parameters():
            p.add_(0.5)
    pub = store.publish(learner)
    assert pub["version"] == 1 and pub["bytes"] == store.nbytes and pub["seconds"] >= pub["wait_seconds"] >= 0
    q = ctx.Queue()
    proc = ctx.Process(target=_child_reads, args=(store, q))
    proc.start()
    version, checksum = q.get(timeout=60)
    proc.join()
    assert version == 1 and checksum == pytest.approx(state_checksum(learner), rel=1e-9)
    follower = tiny()
    assert store.fetch(follower, 1) is None  # already current: nothing is copied
    assert store.fetch(follower, 0)["version"] == 1 and state_checksum(follower) == pytest.approx(state_checksum(learner))


# ----------------------------------------------------------------------------- the loop (real processes)
SMALL = dict(iterations=6, prompts_per_update=8, group_size=4, eval_every=3, eval_problems=24, sft_steps=40, block_size=32,
             max_new=12, n_embd=32, workers=2)


@pytest.fixture(scope="module")
def init_model():
    return warm_start(RLConfig(**SMALL))


@pytest.mark.slow
@pytest.mark.parametrize("mode", ["sync", "async"])
def test_rl_loop_completes_and_accounts_for_every_sample(init_model, mode):
    r = run_rl(RLConfig(**{**SMALL, "mode": mode}), init_model)
    assert r["updates"] == SMALL["iterations"] and len(r["evals"]) >= 3 and len(r["metrics"]) == SMALL["iterations"]
    assert r["used_samples"] == SMALL["iterations"] * SMALL["prompts_per_update"] * SMALL["group_size"]
    assert r["generated_samples"] >= r["used_samples"] + r["dropped_stale_samples"] - SMALL["prompts_per_update"] * SMALL["group_size"]
    assert 0 < r["worker_utilization"] <= 1.0 and 0 < r["learner_utilization"] <= 1.0
    assert r["weights_bytes"] > 0 and r["publish_ms"] > 0 and r["worker_load_ms"] > 0  # weights really moved both ways
    assert 0 < r["rollout_occupancy"] <= 1.0
    if mode == "sync":
        assert r["staleness_max"] == 0 and r["dropped_stale_samples"] == 0 and r["tail_idle_fraction"] is not None
    else:
        assert r["staleness_max"] <= RLConfig().max_staleness


@pytest.mark.slow
def test_async_bound_on_staleness_is_respected_even_with_a_slow_worker(init_model):
    cfg = RLConfig(**{**SMALL, "mode": "async", "max_staleness": 1, "slow_worker": (0, 4.0), "iterations": 8})
    r = run_rl(cfg, init_model)
    assert r["updates"] == 8 and r["staleness_max"] <= 1


@pytest.mark.slow
def test_data_parallel_learner_runs_the_loop(init_model):
    r = run_rl(RLConfig(**{**SMALL, "learner_world": 2}), init_model)
    assert r["updates"] == SMALL["iterations"] and r["config"]["learner_world"] == 2
