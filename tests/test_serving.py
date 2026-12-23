"""Paged KV cache, continuous batching, admission control, load balancing."""

import os
import random
import sys

import pytest
import torch

from dgpt_serving.cluster import LoadBalancer, simulate
from dgpt_serving.engine import Engine, EngineConfig, Request
from dgpt_serving.metrics import percentile, summarize
from dgpt_serving.paged_cache import PagedKVCache
from dgpt_serving.workload import WorkloadConfig, generate
from model import GPT, GPTConfig

COST = lambda kind, n: 0.001 * n if kind == "prefill" else 0.010  # noqa: E731  (decode is launch-bound: flat in batch size)


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    return GPT(GPTConfig(vocab_size=96, block_size=64, n_layer=2, n_head=2, n_embd=32, dropout=0.0)).eval()


def reference(model, req):
    out = model.generate(torch.tensor([req.prompt]), req.max_new_tokens, temperature=0, use_cache=True)
    return out[0].tolist()[len(req.prompt):]


def requests(n, seed=0, vocab=96, plen=(3, 24), olen=(2, 24), prefix=None, rate=50.0):
    rng, t, out = random.Random(seed), 0.0, []
    for i in range(n):
        t += rng.expovariate(rate)
        head = list(prefix) if prefix and rng.random() < 0.7 else []
        prompt = head + [rng.randrange(vocab) for _ in range(rng.randint(*plen))]
        out.append(Request(i, prompt, rng.randint(*olen), arrival=t))
    return out


# ----------------------------------------------------------------------------- the cache
def make_cache(num_blocks=12, block_size=4, prefix=True):
    return PagedKVCache(n_layer=1, n_head=1, head_dim=2, num_blocks=num_blocks, block_size=block_size,
                        enable_prefix_cache=prefix)


def fill(cache, sid, tokens):
    cached = cache.allocate(sid, tokens)
    assert cached is not None
    cache.set_length(sid, len(tokens))
    cache.register(sid, tokens)
    return cached


def test_books_balance_under_random_operations():
    rng = random.Random(1)
    cache = make_cache(num_blocks=10, block_size=4)
    live, next_id = {}, 0
    for _ in range(600):
        op = rng.random()
        if op < 0.4 or not live:
            toks = [rng.randrange(3) for _ in range(rng.randint(1, 14))]  # tiny vocab: lots of shared prefixes
            if cache.allocate(next_id, toks) is not None:
                cache.set_length(next_id, len(toks))
                cache.register(next_id, toks)
                live[next_id] = toks
                next_id += 1
        elif op < 0.75:
            sid = rng.choice(list(live))
            if cache.append_slot(sid):
                live[sid].append(rng.randrange(3))
                cache.set_length(sid, len(live[sid]))
                cache.register(sid, live[sid])
        else:
            sid = rng.choice(list(live))
            del live[sid]
            cache.free(sid)
        cache.check_invariants()


def test_prefix_blocks_are_shared_and_the_last_token_is_never_cached():
    cache = make_cache()
    a = list(range(10))
    assert fill(cache, 1, a) == 0
    assert cache.allocate(2, a + [99]) == 8  # two full blocks shared
    assert cache.seqs[2].blocks[:2] == cache.seqs[1].blocks[:2]
    assert cache._ref[cache.seqs[1].blocks[0]] == 2
    cache.free(2)
    assert cache.allocate(3, list(range(8))) == 4  # exact multiple: one block is recomputed for its logits
    cache.check_invariants()


def test_freed_prefix_stays_cached_then_is_evicted_lru_first():
    cache = make_cache(num_blocks=4, block_size=4)
    fill(cache, 1, list(range(8)))
    cache.free(1)  # two evictable blocks, two free
    assert cache.stats()["cached_blocks"] == 2
    assert cache.allocate(2, list(range(8)) + [50]) == 8  # revived straight from the cache
    cache.free(2)
    fill(cache, 3, [70 + i for i in range(13)])  # needs all four blocks: evicts the cached ones
    assert cache.stats()["cached_blocks"] == 0
    cache.check_invariants()
    cache.free(3)
    assert cache.allocate(4, list(range(8)) + [50]) == 0  # the old prefix is gone


def test_allocation_failure_changes_nothing():
    cache = make_cache(num_blocks=3, block_size=4)
    fill(cache, 1, list(range(8)))
    before = (cache.num_available, dict(cache._index), list(cache._ref))
    assert cache.allocate(2, list(range(40, 52))) is None
    assert (cache.num_available, dict(cache._index), list(cache._ref)) == before
    assert 2 not in cache.seqs


def test_fragmentation_is_bounded_by_one_partial_block_per_sequence():
    paged, contiguous = make_cache(num_blocks=64, block_size=4), make_cache(num_blocks=4, block_size=64)
    for cache in (paged, contiguous):
        fill(cache, 1, list(range(10)))
    assert paged.stats()["allocated_slots"] == 12 and paged.stats()["fragmentation"] == pytest.approx(2 / 12)
    assert contiguous.stats()["fragmentation"] == pytest.approx(1 - 10 / 64)  # block_size == max_len


def test_hash_collisions_cannot_share_wrong_blocks():
    cache = make_cache()
    fill(cache, 1, list(range(9)))
    cache._chain = lambda parent, chunk: 42  # every block collides
    cache._index = {42: cache.seqs[1].blocks[0]}
    cache._hash[cache.seqs[1].blocks[0]] = 42
    assert cache.match_prefix([100, 101, 102, 103, 104, 105]) == []  # same key, different tokens: rejected


# ----------------------------------------------------------------------------- the engine
CONFIGS = {
    "roomy": dict(block_size=4, num_blocks=200, max_num_seqs=6),
    "tight": dict(block_size=4, num_blocks=14, max_num_seqs=8),  # forces preemption
    "one_block_per_token": dict(block_size=1, num_blocks=300, max_num_seqs=5),
    "contiguous_like": dict(block_size=64, num_blocks=8, max_num_seqs=8),
    "static": dict(block_size=4, num_blocks=200, max_num_seqs=4, policy="static"),
    "no_prefix_cache": dict(block_size=4, num_blocks=200, max_num_seqs=6, enable_prefix_cache=False),
}


@pytest.mark.parametrize("name", list(CONFIGS))
def test_outputs_equal_plain_generate_under_every_scheduler_config(model, name):
    reqs = requests(18, seed=3, prefix=[5, 6, 7, 8, 9, 10, 11, 12])
    eng = Engine(model, EngineConfig(**CONFIGS[name]), cost_fn=COST)
    simulate(reqs, [eng])
    assert all(r.status == "finished" for r in reqs)
    for r in reqs:
        assert r.output == reference(model, r), f"request {r.id} diverged under {name}"
    eng.cache.check_invariants()
    assert eng.cache.stats()["used_blocks"] == 0  # everything was returned
    if name == "tight":
        assert eng.counters["preemptions"] > 0  # the scenario really exercised preemption


def test_preempted_requests_resume_and_show_the_stall_in_their_latency(model):
    reqs = requests(14, seed=5)
    eng = Engine(model, EngineConfig(**CONFIGS["tight"]), cost_fn=COST)
    res = simulate(reqs, [eng])
    victim = max(reqs, key=lambda r: r.preemptions)
    assert victim.preemptions > 0 and res["preemptions"] == sum(r.preemptions for r in reqs)
    gaps = [b - a for a, b in zip(victim.token_times, victim.token_times[1:])]
    assert max(gaps) > 3 * 0.010  # a stall far longer than one decode step


def test_shared_prefixes_hit_the_cache_without_changing_outputs(model):
    prefix = list(range(20, 36))
    reqs = requests(16, seed=2, prefix=prefix)
    on = Engine(model, EngineConfig(**CONFIGS["roomy"]), cost_fn=COST)
    simulate(reqs, [on])
    assert on.metrics()["prefix_hit_rate"] > 0.2
    assert all(r.output == reference(model, r) for r in reqs)
    fresh = requests(16, seed=2, prefix=prefix)
    off = Engine(model, EngineConfig(**{**CONFIGS["roomy"], "enable_prefix_cache": False}), cost_fn=COST)
    simulate(fresh, [off])
    assert off.metrics()["prefix_hit_rate"] == 0
    assert [r.output for r in fresh] == [r.output for r in reqs]
    assert on.counters["prefill_tokens"] - on.counters["prefill_cached_tokens"] < off.counters["prefill_tokens"]


def test_admission_control_rejects_what_can_never_run_and_sheds_load(model):
    eng = Engine(model, EngineConfig(block_size=4, num_blocks=6, max_num_seqs=2, max_queue=2), cost_fn=COST)
    too_long = Request(1, [1] * 60, 10)  # 70 tokens > the model's 64-token context
    too_big = Request(2, [1] * 20, 10)  # 30 tokens = 8 blocks > a 6-block cache
    empty = Request(3, [], 5)
    for r in (too_long, too_big, empty):
        assert not eng.add_request(r)
        assert r.status == "rejected" and r.reject_reason
    assert "context" in too_long.reject_reason and "cache" in too_big.reject_reason
    ok = [Request(10 + i, [1, 2, 3], 4) for i in range(4)]
    accepted = [eng.add_request(r) for r in ok]
    assert accepted == [True, True, False, False] and ok[2].reject_reason.startswith("queue full")
    assert eng.counters["rejected"] == 5


def test_admission_never_overcommits_the_cache(model):
    reqs = requests(30, seed=9, rate=500.0)  # a burst
    eng = Engine(model, EngineConfig(block_size=4, num_blocks=20, max_num_seqs=16, watermark=0.1), cost_fn=COST)
    for r in sorted(reqs, key=lambda r: r.arrival):
        eng.add_request(r, r.arrival)
    t = 0.0
    while eng.has_work():
        t += eng.step(t).elapsed
        assert eng.cache.stats()["used_blocks"] <= 20
        eng.cache.check_invariants()
    assert all(r.status == "finished" for r in reqs)


def test_head_of_queue_is_not_overtaken(model):
    eng = Engine(model, EngineConfig(block_size=4, num_blocks=9, max_num_seqs=8), cost_fn=COST)
    runner, big, small = Request(0, list(range(10, 22)), 20), Request(1, list(range(30)), 4), Request(2, [1, 2], 2)
    for r in (runner, big, small):
        eng.add_request(r)
    eng.step(0.0)  # `runner` takes 3 of 9 blocks; `big` needs 8 and must wait
    assert [r.id for r in eng.waiting] == [1, 2]  # `small` would fit but may not jump the queue
    assert small.status == "waiting"


def test_temperature_sampling_is_reproducible_per_request_seed(model):
    def run():
        reqs = requests(6, seed=4)
        for r in reqs:
            r.temperature, r.seed = 0.9, 1000 + r.id
        simulate(reqs, [Engine(model, EngineConfig(**CONFIGS["roomy"]), cost_fn=COST)])
        return [r.output for r in reqs]

    assert run() == run()


# ----------------------------------------------------------------------------- policies and clusters
def run_policy(model, policy, n=24, rate=200.0, **cfg):
    reqs = requests(n, seed=11, rate=rate, olen=(2, 40), plen=(3, 12))
    eng = Engine(model, EngineConfig(**{**CONFIGS["roomy"], "policy": policy, **cfg}), cost_fn=COST)
    return simulate(reqs, [eng])


def test_continuous_batching_beats_static_batching_and_sequential_serving(model):
    cont = run_policy(model, "continuous", max_num_seqs=8)
    static = run_policy(model, "static", max_num_seqs=8)
    seq = run_policy(model, "static", max_num_seqs=1)
    assert cont["throughput_tok_s"] > static["throughput_tok_s"] > seq["throughput_tok_s"]
    assert cont["ttft_p99"] < static["ttft_p99"] and cont["e2e_p99"] < seq["e2e_p99"]


def test_static_policy_never_admits_while_a_batch_is_running(model):
    reqs = requests(10, seed=1, rate=1000.0)
    eng = Engine(model, EngineConfig(**{**CONFIGS["roomy"], "policy": "static", "max_num_seqs": 3}), cost_fn=COST)
    for r in reqs:
        eng.add_request(r, r.arrival)
    t, seen = 0.0, []
    while eng.has_work():
        before = len(eng.running)
        t += eng.step(t).elapsed
        seen.append((before, len(eng.running)))
    assert all(before == 0 or after <= before for before, after in seen)  # the batch only shrinks until empty


def test_cluster_run_is_deterministic_and_complete(model):
    def run():
        reqs = generate(WorkloadConfig(n_requests=30, rate=100.0, max_total=64, seed=2))
        engines = [Engine(model, EngineConfig(**CONFIGS["roomy"]), cost_fn=COST) for _ in range(2)]
        out = simulate(reqs, engines, "least_loaded")
        return out, [r.output for r in reqs]

    (a, outs_a), (b, outs_b) = run(), run()
    assert a == b and outs_a == outs_b and a["finished"] == 30 and a["rejected"] == 0


def test_load_balancer_policies(model):
    engines = [Engine(model, EngineConfig(**CONFIGS["roomy"]), cost_fn=COST) for _ in range(3)]
    from dgpt_serving.cluster import Replica

    reps = [Replica(i, e) for i, e in enumerate(engines)]
    rr = LoadBalancer("round_robin")
    assert [rr.pick(Request(i, [1], 1), reps).index for i in range(6)] == [0, 1, 2, 0, 1, 2]
    engines[0].add_request(Request(90, [1], 1))
    engines[1].add_request(Request(91, [1], 1))
    assert LoadBalancer("least_loaded").pick(Request(1, [1], 1), reps).index == 2
    aff = LoadBalancer("prefix_affinity", affinity_tokens=4)
    a, b = Request(1, [1, 2, 3, 4, 5], 1), Request(2, [1, 2, 3, 4, 9, 9], 1)
    assert aff.pick(a, reps) is aff.pick(b, reps)  # same first 4 tokens, same home
    with pytest.raises(ValueError):
        LoadBalancer("nope")


def test_prefix_affinity_raises_cache_hits_over_round_robin_and_replicas_cut_makespan(model):
    cfg = WorkloadConfig(n_requests=60, rate=300.0, shared_prefix_fraction=0.9, n_shared_prefixes=3,
                         shared_prefix_len=16, prompt_mean=20, output_mean=10, max_total=64, seed=5)

    def run(policy, replicas):
        engines = [Engine(model, EngineConfig(**CONFIGS["roomy"]), cost_fn=COST) for _ in range(replicas)]
        return simulate(generate(cfg), engines, policy)

    hit = lambda r: sum(x["prefix_hit_rate"] for x in r["replicas"]) / len(r["replicas"])  # noqa: E731
    assert hit(run("prefix_affinity", 3)) > hit(run("round_robin", 3))
    assert run("least_loaded", 3)["makespan_s"] < run("least_loaded", 1)["makespan_s"]


# ----------------------------------------------------------------------------- metrics and workload
def test_percentiles():
    assert percentile([], 50) is None
    assert percentile([5], 99) == 5
    assert percentile([1, 2, 3, 4], 50) == 2.5
    assert percentile(range(101), 99) == 99


def test_summary_definitions():
    r = Request(1, [1], 3, arrival=1.0)
    r.status, r.output, r.token_times, r.finish_time = "finished", [7, 8, 9], [1.5, 1.6, 2.6], 2.6
    s = summarize([r, Request(2, [1], 1)])
    assert s["ttft_p50"] == pytest.approx(0.5)  # arrival -> first token
    assert s["itl_p99"] == pytest.approx(0.99 * 1.0 + 0.01 * 0.1, rel=1e-6)  # gaps 0.1 and 1.0
    assert s["tpot_p50"] == pytest.approx((2.6 - 1.5) / 2)
    assert s["e2e_p50"] == pytest.approx(1.6) and s["finished"] == 1 and s["output_tokens"] == 3


def test_workload_is_deterministic_and_respects_limits():
    cfg = WorkloadConfig(n_requests=200, max_total=48, shared_prefix_fraction=0.5, shared_prefix_len=12, seed=3)
    a, b = generate(cfg), generate(cfg)
    assert [(r.prompt, r.max_new_tokens, r.arrival) for r in a] == [(r.prompt, r.max_new_tokens, r.arrival) for r in b]
    assert all(len(r.prompt) + r.max_new_tokens <= 48 and r.max_new_tokens >= 1 for r in a)
    assert all(x.arrival <= y.arrival for x, y in zip(a, a[1:]))
    heads = {tuple(r.prompt[:12]) for r in a}
    assert len(heads) < 120  # many requests start with one of the few shared prefixes


def test_serving_benchmark_quick_run_has_every_table_and_sound_invariants():
    """Runs the real benchmark end to end on CPU. Only timing-independent facts are asserted."""
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
    from benchmarks import serving_bench

    out = serving_bench.run("cpu", quick=True)
    assert out["calibration"]["sequential_capacity_req_s"] > 0
    for key in ("policies", "load_sweep", "paging", "prefix", "cluster"):
        assert out[key]["status"] == "ok" and out[key]["rows"]
    assert all(row[1] == 24 for row in out["policies"]["rows"])  # every request finished under every policy
    small, contiguous = out["paging"]["rows"]
    assert small[3] < contiguous[3]  # paging wastes less of the allocated memory
    assert small[2] >= contiguous[2]  # and so keeps at least as many requests running
    off, on = out["prefix"]["rows"]
    assert off[1] == 0 and on[1] > 0 and on[2] < off[2]  # hits skip prompt computation


def test_engine_records_the_logprob_of_every_sampled_token(model):
    greedy = Request(0, [1, 2, 3, 4, 5], 6)
    sampled = Request(1, [5, 4, 3], 6, temperature=0.8, seed=5)
    eng = Engine(model, EngineConfig(**CONFIGS["roomy"]), cost_fn=COST)
    simulate([greedy, sampled], [eng])
    for r in (greedy, sampled):
        assert len(r.logprobs) == len(r.output) and all(lp <= 0 for lp in r.logprobs)
        # recompute from scratch: P(token | everything before it) under the same temperature
        seq = torch.tensor([r.prompt + r.output])
        with torch.no_grad():
            logits, _ = model(seq)
        temp = r.temperature or 1.0
        lp = torch.log_softmax(logits[0, len(r.prompt) - 1 : -1].float() / temp, dim=-1)
        want = lp.gather(1, torch.tensor(r.output)[:, None])[:, 0]
        torch.testing.assert_close(torch.tensor(r.logprobs), want, atol=2e-4, rtol=1e-4)
