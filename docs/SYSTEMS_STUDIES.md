# Systems studies: serving, performance model, fault tolerance, RL loop

Four studies sit on top of the training engine. Each was built as *question → prediction → measurement →
what was wrong with the prediction*, and each writes a JSON file that `benchmarks/report.py` turns into
tables. **This page carries no benchmark numbers on purpose**: every figure lives in
[`benchmarks/RESULTS.md`](../benchmarks/RESULTS.md) (sections 6–9) and the README blocks generated from the same
JSON, so they cannot drift from the recorded runs.

Everything below was measured on a CPU (Apple M-series, Gloo, one machine). **No NVIDIA GPU, NCCL, vLLM or
Hugging Face baseline has been run for these studies.** Where a GPU result would change the conclusion, the
section says so.

| Study | Code | Run | Tests | RESULTS.md |
|---|---|---|---|---|
| LLM serving engine | `dgpt_serving/` | `python benchmarks/serving_bench.py` | `tests/test_serving.py` | §6 |
| Distributed performance model | `dgpt_perf/` | `python benchmarks/perfmodel_bench.py` | `tests/test_perfmodel.py` | §7 |
| Fault tolerance | `dgpt_ft/` | `python benchmarks/ft_bench.py` | `tests/test_fault_tolerance.py` | §8 |
| RL post-training loop | `dgpt_rl/` | `python benchmarks/rl_bench.py` | `tests/test_rl.py` | §9 |

## 1. Serving engine (`dgpt_serving/`)

**Question.** What do continuous batching, a paged KV cache and prefix sharing buy over the existing
one-request-at-a-time `GPT.generate`, and what do they cost?

**Method.** Poisson arrivals with log-normal prompt/output lengths; a virtual clock advanced by the *real,
device-synchronised* time of each engine iteration, so queueing, TTFT, inter-token latency and end-to-end latency are
computed the way a load test would, without waiting wall-clock for arrivals. Replicas are modelled as independent
devices behind a load balancer.

**Correctness first.** Token output of the engine must equal `GPT.generate` under every scheduler setting
(static/continuous, small blocks, preemption by recompute, prefix hits). The tests enforce it, and
`PagedKVCache.check_invariants()` (ref-counts, free list, block tables) runs inside them.

**What the recorded run shows (see §6).** Continuous batching beats static batching and sequential decoding once
load is high; paging fits more concurrent sequences than a contiguous allocation of the same size because
internal fragmentation is bounded by one block per sequence; prefix caching reaches a high hit rate. Two results
are *not* flattering and are kept: at batch size 1 the engine is slower than the raw loop (scheduling and
gather overhead on a tiny model), and on this small CPU model a high prefix-hit rate does not translate into a
measurable throughput gain. Prefix-affinity load balancing did not beat least-loaded on tail TTFT here.

**Not measured.** vLLM / Hugging Face `generate` on the same GPU (the honest reference), CUDA numbers, a real
tokenizer and real model sizes. The attention over the paged cache is a gather followed by SDPA, not a fused
paged-attention kernel.

## 2. Distributed performance model (`dgpt_perf/`)

**Question.** Can the step time and memory of DDP and FSDP be *predicted* from a fit of the collectives plus a
single-process compute measurement, and where does the prediction fail?

**Method.** Fit `time = alpha + bytes / beta` per collective by relative-error-weighted least squares, check it
on held-out sizes, then predict the step time with an overlap-aware interval (DDP) or a per-block collective count
(FSDP2: two all-gathers + one reduce-scatter per block, plus the root). Persistent memory follows FSDP2's dim-0
chunking, so padding is modelled rather than ignored.

**What the recorded run shows (see §7).** The model picks the cheaper strategy correctly, persistent memory is
exact, and the step-time intervals are *missed*, by a small margin for DDP and a larger one for FSDP. The FSDP
miss is attributed to unmodelled Python-side unshard/reshard overhead — an explanation consistent with the
size of the gap, not an isolated measurement. An "independent processes" baseline separates CPU contention among the
W worker processes from true communication cost; without it the model looks far worse than it is.

**Not measured.** NCCL bandwidth (the collectives here are Gloo on one chip, so beta describes memory copies, not
a link), peak activation memory (CPU has no allocator high-water mark; the activation model is implemented and
unit-tested but not validated against a measurement), multi-node behaviour.

## 3. Fault tolerance (`dgpt_ft/`)

**Question.** How fast are failures detected, does a restart from the latest checkpoint reproduce the loss curve,
and can a straggler be named from per-rank telemetry?

**Method.** A supervisor launches ranks, reads heartbeats and process exits, and restarts the job from the newest
complete checkpoint. Faults are injected by the worker itself (kill, exception, hang, slow-down, kill while a
checkpoint is being written). Checkpoints are written to a temp dir and published by an atomic rename of a `LATEST`
pointer, so a crash mid-write leaves the previous checkpoint intact. Data is a pure function of `(step, rank, seed)`,
which is what makes the post-restart curve comparable.

**What the recorded run shows (see §8).** Exits are seen within a poll interval, a hang is found by the heartbeat
timeout and the culprit rank is named by progress, the Gloo collective timeout is a slower backstop, and restarts
reproduce the curve — bit-identically with 2 ranks, to float rounding with 3. The 3-rank difference is real and
small; the probable cause (reduction order depending on gradient-buffer layout in the first iteration after a
restart) is a hypothesis that was not isolated. The straggler detector, which compares each rank's forward time
with the leave-one-out median, needed DDP's buffer broadcast turned off: with it on, the forward pass contains a
collective and every rank looks equally slow.

**Not measured.** NCCL watchdog behaviour, GPU-memory-resident state, multi-node failures, or a machine actually
losing power.

## 4. RL post-training loop (`dgpt_rl/`)

**Question.** In a rollout-workers + learner loop, where does utilization go, what does asynchrony buy, what does it
cost in staleness, and what are length-aware dispatch and batching worth?

**Method.** A task with a checkable answer (add two numbers; copy a string whose length is heavy-tailed, so some
rollouts are many times longer than the median). Rollouts come from the continuous-batching engine of §1 and record
their own log-probabilities; the learner is a PPO-clip policy-gradient step with a group-mean baseline, optionally
DDP; weights move through a shared-memory store with a version counter. Sync mode alternates rollout and update;
async mode keeps `depth` jobs in flight and drops samples older than a staleness bound.

**Correctness first.** The first update on engine-generated samples has ratio 1 (the engine's batched, paged
decoding reproduces a full forward pass's log-probs); the gradient does not depend on micro-batching or ordering;
a 2-rank DDP step equals a single-process step (this caught a real bug: the loss denominator must be the *global*
token count, not each rank's own); the staleness bound is enforced even with a slow worker.

**What the recorded run shows (see §9).** RL improves greedy accuracy on held-out addition problems for every seed
in both modes (the gain is a few points; sampling noise is about 2–3 points, so the claim rests on consistent signs
across seeds, not on any one number). Async trades a staleness of about one version for markedly higher worker and
learner busy fractions; a slow worker hurts sync far more than async; sorting learner micro-batches by length
removes most padding. Length-aware *dispatch* made no meaningful difference on this workload, which is reported
as a null result.

**Not measured.** GPU utilization on either side, NCCL/network weight broadcast (the sync cost here is a same-host
memory copy, a floor), FSDP on the learner, and an LLM-scale model or task. "Utilization" is the CPU-busy
fraction of small processes sharing one chip: it shows *where waiting happens*, not what a GPU cluster would show.
Async runs are not bit-reproducible by construction (arrival order depends on timing).

## Reproducing

```bash
python benchmarks/serving_bench.py      # ~minutes on a laptop CPU; --quick for a smoke run
python benchmarks/perfmodel_bench.py
python benchmarks/ft_bench.py
python benchmarks/rl_bench.py           # ~8 minutes; uses 3 rollout processes + a 2-thread learner
python benchmarks/report.py             # regenerates RESULTS.md and the README blocks from the JSON
python -m pytest tests -q               # includes the real-process tests
```

`scripts/gpu_verify.sh` additionally runs the serving benchmark, and — when it finds 2+ GPUs — the performance-model
and fault-tolerance benchmarks over NCCL. Those records do not exist yet.
