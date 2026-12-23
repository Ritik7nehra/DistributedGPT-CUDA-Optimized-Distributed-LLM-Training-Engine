# DistributedGPT — CUDA-Optimized Distributed LLM Training Engine

[![CI](https://github.com/Ritik7nehra/DistributedGPT-CUDA-Optimized-Distributed-LLM-Training-Engine/actions/workflows/ci.yml/badge.svg)](https://github.com/Ritik7nehra/DistributedGPT-CUDA-Optimized-Distributed-LLM-Training-Engine/actions/workflows/ci.yml)

A from-scratch GPT training engine covering the systems stack end to end: a small PyTorch
Transformer, DDP and FSDP2 training, custom CUDA kernels, benchmarks, SLURM jobs and a
KV-cache inference service. **Every claim here is backed by a test or a recorded measurement —
and what could not be measured is stated, not estimated.**

**Contents:** [Quick start](#quick-start) · [Verified results](#verified-results) · [What's in the box](#whats-in-the-box) · [CUDA results](#cuda-results-nvidia-gpu) · [LLM serving](#llm-serving-engine) · [Performance model](#distributed-performance-model) · [Fault tolerance](#fault-tolerance) · [RL loop](#rl-post-training-loop) · [Distributed training](#distributed-training) · [Custom CUDA kernels](#custom-cuda-kernels) · [Inference API](#inference-api) · [Layout](#repository-layout) · [License](#license)

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python scripts/prepare_data.py                       # offline corpus -> data/input.txt (prints its sha256)
python src/train.py --data data/input.txt --config configs/tiny.yaml     # CPU / MPS / CUDA auto-detected
python src/generate.py --checkpoint checkpoints/ckpt.pt --prompt "def " --max-new-tokens 200
pytest tests/ -q
```

`--set model.norm=rmsnorm --set model.flash=false` override any config value; `--seed`, `--resume`,
`--compile` and `--peak-tflops` (for MFU) are supported. Every run writes `summary.json`
(config, environment, corpus hash, val loss / perplexity / bits-per-char, tokens/s, MFU, peak memory).
To train on public text instead: `python scripts/prepare_data.py --source shakespeare` (downloads ~1 MB).

## Verified results

<!-- RESULTS:START -->
Recorded on: **Apple M6** (mps/cpu; PyTorch 2.16.0; commit `d08db83`); **Tesla T4** (cuda; PyTorch 2.14.1+cu130; commit `0f9f227`). Each row names the hardware it was measured on; full tables are in [`benchmarks/RESULTS.md`](benchmarks/RESULTS.md).

| Area | Result |
|---|---|
| Test suite (Apple M6) | **128 passed**, 0 failed, 9 skipped (skipped = tests that need hardware this machine lacks; commit `d08db83`, local changes) |
| DDP / FSDP2 = single process (Apple M6) | max parameter difference **7.5e-09** over 5 configurations (up to 4 ranks, with gradient accumulation; gloo) |
| Test suite (Tesla T4) | **190 passed**, **2 failed**, 3 skipped (skipped = tests that need hardware this machine lacks; commit `0f9f227`) - listed in [`benchmarks/RESULTS.md`](benchmarks/RESULTS.md) |
| DDP / FSDP2 = single process (Tesla T4) | max parameter difference **6.0e-08** over 5 configurations (up to 4 ranks, with gradient accumulation; gloo) |
| Language-model quality | val loss **2.111 +- 0.008** nats/char (3.05 bits/char, 3 seeds, 1500 steps) vs unigram 3.19 and bigram 2.47 (Apple M6 (MPS GPU)) |
| KV-cache decoding (CPU) | **1.57x - 9.8x** vs recomputing, output identical in 6/6 configurations (Apple M6) |
| KV-cache decoding (GPU) | **0.91x - 1.6x** vs recomputing, output identical in 6/6 configurations (Tesla T4) - **slower than recomputing in some configurations** (see the decode table in RESULTS.md) |
| SDPA attention (cpu) | 1.1x vs explicit softmax at T=512; max \|diff\| 2.1e-07 (Apple M6) |
| SDPA attention (mps) | 1.2x vs explicit softmax at T=512; max \|diff\| 2.4e-07 (Apple M6 (MPS GPU)) |
| SDPA attention (cuda) | 1.35x vs explicit softmax at T=512; max \|diff\| 3.0e-07 (Tesla T4) |
| Training throughput (cpu) | 10,112 tokens/s (small model, fp32, Apple M6) |
| bf16 autocast matmul (cpu) | 435x **slower** (so AMP is off on CPU) (Apple M6) |
| Training throughput (mps) | 74,497 tokens/s (small model, bf16, Apple M6 (MPS GPU)); 1.8x the fp32 run of the same model (41,849 tokens/s) |
| bf16 autocast matmul (mps) | 3.3x faster than fp32 (Apple M6 (MPS GPU)) |
| Training throughput (cuda) | 22,763 tokens/s (medium model, fp16, Tesla T4); 4.1x the fp32 run of the same model (5,560 tokens/s) |
| bf16 autocast matmul (cuda) | 1.8x **slower** than fp32 (this GPU has no native bf16); fp16 autocast is 5.1x faster, which train.py now selects (Tesla T4) |
| Custom CUDA RMSNorm kernel | **2.3x - 5.6x** faster than PyTorch eager across 3 shapes (best 223 GB/s = 70% of the 320 GB/s peak, fp32, max \|err\| 1e-06, Tesla T4); **0.76x - 1.32x** vs `torch.compile` (>1 = kernel faster); forward pass only |
| Single-GPU training run (cuda) | 114,907 tokens/s, MFU 12.6%, 10.8M params, 1000 steps, val loss 1.652 (float16 autocast, Tesla T4) |
<!-- RESULTS:END -->

Full tables, methodology and hardware: [`benchmarks/RESULTS.md`](benchmarks/RESULTS.md).
**What the two NVIDIA runs (one Tesla T4, Colab) covered.** The first run built and timed the custom CUDA kernel and
exposed three problems that were fixed in code: the GPU pytest + equivalence step crashed on a package-name clash with
dask's `distributed` (our folder is now `dgpt_dist`), one out-of-memory variant discarded the whole training-step suite,
and training used emulated bf16, which is slower than fp32 on a T4 (it now picks fp16 on GPUs without native bf16). The
second run (commit `0f9f227`) re-measured everything with those fixes, so the training-step suite keeps its other rows
(the OOM variant is one row), training runs in fp16, and the CUDA-graph decoder and the CUDA profiler have now run on a
real GPU. **One thing is not clean:** the GPU pytest step ran for the first time and **2 tests failed**; that run did
not record which ones (`scripts/verify_all.py` now records the test ids and the output tail, so the next run names
them). The DDP / FSDP2 equivalence checks passed (Gloo; with one GPU there is no NCCL path to check). The
"+local changes" tag on some second-run lines is the run overwriting its own tracked result files; the dirty check now
ignores those. **Still not measured:** NCCL scaling and FSDP memory savings (they need 2+ GPUs). One command records
everything: `bash scripts/gpu_verify.sh`
([`docs/GPU_VERIFICATION.md`](docs/GPU_VERIFICATION.md) — Kaggle's 2×T4 or the Colab notebook).

## What's in the box

| Phase | Capability | Implementation | How it is verified |
|---|---|---|---|
| 1 | GPT baseline | char tokenizer, vectorised dataset, causal attention (SDPA or explicit), LayerNorm/RMSNorm, tied embeddings | unit tests; multi-seed study vs unigram/bigram baselines |
| 2 | Multi-GPU DDP | `train(strategy="ddp")`, gradient accumulation with `no_sync` | **params equal a single process** after 4 steps (`verify_equivalence.py`) |
| 3 | FSDP2 | `fully_shard` per block, activation checkpointing, full-state-dict checkpoints | same equivalence check; memory benchmark needs GPUs |
| 4 | Custom CUDA | vector-add + RMSNorm kernels, autograd wrapper, PyTorch fallback | analytic backward `gradcheck`ed on CPU; kernel correctness tests run on GPU |
| 5 | Benchmarks | warmup + sync + repeats, JSON results with hardware fingerprint | `benchmarks/run_all.py` → `RESULTS.md` is generated, never hand-edited |
| 6 | HPC + monitoring | SLURM single/multi-node (DDP or FSDP), JSONL metrics, GPU monitor | CPU launcher `dgpt_dist/launch_local.py` exercises the same code path |
| 7 | Inference | FastAPI single/batch generation, **KV cache**, weights-only checkpoint loading | cached output ≡ uncached output (tests + benchmark column); API tests |

Highlights beyond the original baseline: real gradient accumulation (it was configured but
ignored), exact resume (weights + optimizer + RNG), deterministic seeds and a fixed validation
set, bf16 autocast on CUDA and Apple MPS, fused attention, a single `train_step` shared by every
strategy so one equivalence test covers them all.

## CUDA results (NVIDIA GPU)

<!-- CUDA:START -->
Generated by `python benchmarks/report.py` from `benchmarks/results/*.json`: every number was measured by the scripts in this repository on the hardware named, and anything that failed or was skipped is listed as such.

### Tesla T4 (1 GPU, 14.6 GB)

Tesla T4, 1 GPU(s), CUDA 13.0, NCCL 2.30.7 - x86_64, 2 logical CPUs, 12.7 GB RAM, Python 3.13.18, PyTorch 2.14.1+cu130, commit `0f9f227`

**Causal attention fwd+bwd (B=8, C=384, H=6)**

| T | manual ms | SDPA ms | speedup | max \|diff\| |
|---|---|---|---|---|
| 128 | 2.933 | 2.23 | 1.32 | 2.4e-07 |
| 256 | 4.513 | 3.463 | 1.3 | 1.8e-07 |
| 512 | 11.955 | 8.883 | 1.35 | 3.0e-07 |

_manual = explicit softmax(QK^T)V with a mask; SDPA = F.scaled_dot_product_attention._

**Normalisation (8192x1024, fp32)**

| op | fwd ms | fwd GB/s | fwd+bwd ms |
|---|---|---|---|
| LayerNorm | 0.32 | 209.4 | 2.29 |
| RMSNorm (reference math) | 1.166 | 57.5 | 6.111 |
| RMSNorm (ops.rmsnorm: CUDA kernel if available) | 0.291 | 230.5 | 5.752 |

_GB/s = (read+write bytes)/time; compare with the device's peak memory bandwidth._

**Autoregressive decoding (greedy)**

| model | batch | new tokens | no-cache tok/s | KV-cache tok/s | speedup | identical output |
|---|---|---|---|---|---|---|
| tiny | 1 | 64 | 387.0 | 367.0 | 0.95 | yes |
| tiny | 1 | 192 | 447.0 | 425.0 | 0.95 | yes |
| tiny | 8 | 192 | 2533.0 | 3396.0 | 1.34 | yes |
| small | 1 | 64 | 272.0 | 248.0 | 0.91 | yes |
| small | 1 | 192 | 286.0 | 279.0 | 0.98 | yes |
| small | 8 | 192 | 1063.0 | 1653.0 | 1.56 | yes |

_Window is at most block_size; beyond it both paths re-encode the window._

**Training step throughput (batch 32, random tokens)**

| model | variant | step ms | tokens/s | MFU | peak GB |
|---|---|---|---|---|---|
| small | manual attn + LayerNorm | 221.4 | 37003.0 | 0.041 | 1.63 |
| small | SDPA + LayerNorm | 200.7 | 40818.0 | 0.045 | 1.35 |
| small | SDPA + RMSNorm | 219.0 | 37405.0 | 0.041 | 1.35 |
| small | SDPA + LayerNorm + fp16 | 65.3 | 125421.0 | 0.138 | 0.87 |
| small | SDPA + RMSNorm + fp16 (CUDA kernel) | 87.6 | 93519.0 | 0.103 | 0.88 |
| medium | manual attn + LayerNorm | OOM | OOM | n/a | OOM |
| medium | SDPA + LayerNorm | 2947.0 | 5560.0 | 0.049 | 10.27 |
| medium | SDPA + RMSNorm | 3029.6 | 5408.0 | 0.047 | 10.28 |
| medium | SDPA + LayerNorm + fp16 | 719.8 | 22763.0 | 0.199 | 6.41 |
| medium | SDPA + RMSNorm + fp16 (CUDA kernel) | 813.4 | 20144.0 | 0.176 | 6.5 |

_MFU only where the device's published peak is known (A100/H100/T4/L4). OOM = did not fit in GPU memory. peak GB = torch.cuda.max_memory_allocated (CUDA only)._

**Batch assembly, 32x128 windows over a 2M-token corpus**

| pipeline | batches/s |
|---|---|
| DataLoader (workers=0) | 5442.0 |
| DataLoader (workers=2) | 645.0 |
| DataLoader (workers=4) | 661.0 |
| TextDataset.batch (vectorised, used by train.py) | 20988.0 |

_Worker start-up is excluded. The old benchmark timed start-up on a tiny in-memory tensor._

**Matmul 4096x4096**

| precision | ms | TFLOPS |
|---|---|---|
| fp32 | 40.65 | 3.381 |
| bf16 autocast | 73.31 | 1.875 |
| fp16 autocast | 7.91 | 17.367 |

_On CPUs without a fast bf16 matmul path, autocast is far slower than fp32 - which is why train.py enables AMP on CUDA only._

**DDP scaling** - _skipped: needs at least 2 devices/processes_

**Peak GPU memory: DDP vs FSDP vs FSDP+activation checkpointing** - _skipped: needs >= 2 CUDA GPUs (memory savings cannot be measured on CPU)_

**Custom CUDA kernels vs PyTorch**

| shape | implementation | ms | GB/s | max \|err\| |
|---|---|---|---|---|
| 4096x1024 | torch eager (reference) | 0.8504 | 39.0 | 0.0e+00 |
| 4096x1024 | CUDA naive (1 thread/row) | 1.3354 | 25.0 | 4.3e-06 |
| 4096x1024 | CUDA optimized (block/row, smem reduce) | 0.1528 | 220.0 | 1.4e-06 |
| 4096x1024 | torch.compile | 0.2021 | 166.0 | 9.5e-07 |
| 16384x1024 | torch eager (reference) | 2.89 | 46.0 | 0.0e+00 |
| 16384x1024 | CUDA naive (1 thread/row) | 4.4089 | 30.0 | 4.3e-06 |
| 16384x1024 | CUDA optimized (block/row, smem reduce) | 0.6015 | 223.0 | 9.5e-07 |
| 16384x1024 | torch.compile | 0.6763 | 198.0 | 9.5e-07 |
| 4096x4096 | torch eager (reference) | 2.4186 | 55.0 | 0.0e+00 |
| 4096x4096 | CUDA naive (1 thread/row) | 4.2933 | 31.0 | 1.0e-05 |
| 4096x4096 | CUDA optimized (block/row, smem reduce) | 1.0684 | 126.0 | 9.5e-07 |
| 4096x4096 | torch.compile | 0.8094 | 166.0 | 1.4e-06 |
| 16M floats | torch a+b | 1.224 | 164.0 | 0 |
| 16M floats | CUDA vector_add | 0.9754 | 206.0 | 0.0e+00 |

_GB/s is effective bandwidth; compare with the GPU's peak (e.g. T4 320 GB/s)._

**Decode overhead: dynamic KV cache vs static cache vs static cache + CUDA graph**

| model | batch | new tokens | dynamic tok/s | static tok/s | static+graph tok/s | graph vs dynamic | dynamic ms/step | graph ms/step | floor ms/step | graph/floor | identical output |
|---|---|---|---|---|---|---|---|---|---|---|---|
| tiny | 1 | 64 | 326.0 | 330.0 | 1414.0 | 4.34 | 3.066 | 0.707 | 0.011 | 64.2 | yes |
| tiny | 1 | 112 | 278.0 | 246.0 | 1757.0 | 6.32 | 3.599 | 0.569 | 0.012 | 49.0 | yes |
| tiny | 8 | 112 | 2752.0 | 2972.0 | 11651.0 | 4.23 | 2.907 | 0.687 | 0.022 | 30.5 | yes |
| small | 1 | 64 | 284.0 | 245.0 | 1021.0 | 3.59 | 3.52 | 0.979 | 0.138 | 7.1 | yes |
| small | 1 | 112 | 224.0 | 241.0 | 1265.0 | 5.66 | 4.473 | 0.79 | 0.141 | 5.6 | yes |
| small | 8 | 112 | 2344.0 | 2211.0 | 7056.0 | 3.01 | 3.412 | 1.134 | 0.189 | 6.0 | yes |

_Static cache is sized to prompt+new tokens (a server would round up to a bucket) and attends over all of it with a mask; the CUDA graph replays the whole step with one launch. ms/step includes the one-off prefill spread over the new tokens. Floor = max(bytes/bandwidth, FLOPs/peak) from src/roofline.py (published datasheet peaks; 'n/a' where no spec is listed). 'graph/floor' = how many times slower than the floor the graph variant is._

**Decode vs the bandwidth floor** (recorded KV-cache decode rows; floor from `src/roofline.py`, Tesla T4 datasheet peaks)

| model | batch | new tokens | measured ms/step | floor ms/step | bound | floor as % of measured | regime |
|---|---|---|---|---|---|---|---|
| tiny | 1 | 64 | 2.72 | 0.0106 | memory | 0.4% | pure decode |
| tiny | 1 | 192 | 2.35 | n/a | n/a | n/a | 8+192 tokens > block_size 128: re-encodes the window each step |
| tiny | 8 | 192 | 2.36 | n/a | n/a | n/a | 8+192 tokens > block_size 128: re-encodes the window each step |
| small | 1 | 64 | 4.03 | 0.136 | memory | 3.4% | pure decode |
| small | 1 | 192 | 3.58 | 0.14 | memory | 3.9% | pure decode |
| small | 8 | 192 | 4.84 | 0.182 | memory | 3.8% | pure decode |

_Across the pure-decode rows the measured step time varies 1.8x while the bandwidth floor varies 17x. Arithmetic intensity is 0.5-3.1 FLOPs/byte against a ridge point of 25, so every step is memory-bound and the floor is bytes/bandwidth._

**Decode step profile** - `small` model, batch 1, 64 new tokens (`scripts/profile_decode.py`)

| variant | wall ms/step | host launches/step | device ops/step | aten calls/step (nested) | GPU busy ms/step | GPU idle |
|---|---|---|---|---|---|---|
| dynamic KV cache | 3.360 | 92 | 92 | 615 | 0.861 | 74% |
| static cache (eager) | 4.528 | 113 | 113 | 742 | 1.075 | 76% |
| static cache + CUDA graph | 1.091 | 2 | 113 | 11 | 0.616 | 44% |

**Training study** (same model, several seeds)

**tesla-t4-x1** - Tesla T4, 1 GPU(s), CUDA 13.0, NCCL 2.30.7 - x86_64, 2 logical CPUs, 12.7 GB RAM, Python 3.13.18, PyTorch 2.14.1+cu130, commit `0f9f227` (+local changes)

1500 steps of `configs/tiny.yaml` on `cuda`, seeds [1, 2, 3], corpus 2,000,000 chars (sha256 `3efc0c329cae10bc...`).

Reference points (nats/char): uniform 4.564, unigram 3.206, bigram 2.504.

| variant | val loss (nats) mean +- std | bits/char | per-seed |
|---|---|---|---|
| baseline (LayerNorm, SDPA attention) | 2.1625 +- 0.0055 | 3.120 | 2.169, 2.162, 2.156 |
| manual attention (should match baseline) | 2.1625 +- 0.0043 | 3.120 | 2.168, 2.162, 2.157 |
| RMSNorm | 2.1655 +- 0.0052 | 3.124 | 2.171, 2.167, 2.158 |
| tied embeddings | 2.2070 +- 0.0053 | 3.184 | 2.202, 2.205, 2.214 |

**Full training run**

**single x1** - Tesla T4, 1 GPU(s), CUDA 13.0, NCCL 2.30.7 - x86_64, 2 logical CPUs, 12.7 GB RAM, Python 3.13.18, PyTorch 2.14.1+cu130, commit `0f9f227` (+local changes)

| params | steps | tokens/step | autocast | tokens/s | MFU | peak GPU mem | final val loss | bits/char |
|---|---|---|---|---|---|---|---|---|
| 10,819,584 | 1000 | 8,192 | float16 | 114,907 | 12.6% | 922 MB | 1.6519 | 2.383 |

_Corpus sha256 `3efc0c329cae10bc...`; MFU uses the GPU's published peak (fp16 tensor-core). Note: GPU has no native bf16 (emulated, slower than fp32): using fp16 autocast with loss scaling._
<!-- CUDA:END -->

**Investigation result (decode on the T4):** the KV cache does not speed up small-batch decoding there because the
step is bound by launching kernels from the host, not by the GPU: the profile shows the GPU idle for most of each
eager step, and replaying the same step as one CUDA graph makes it several times faster with identical output (tables above).
It is still far from the bandwidth floor after that; the profile suggests attention over the padded buffer and the
many tiny kernels as the next suspects (not yet tested). [`docs/DECODE_INVESTIGATION.md`](docs/DECODE_INVESTIGATION.md) has the hypotheses, the
predictions written before the run, which held, and what is still untested (context sweep, fused kernels).
Tools: `src/static_decode.py` (static cache + CUDA graph), `src/roofline.py`, `scripts/profile_decode.py`.

## LLM serving engine

`dgpt_serving/` is a small inference server core built on the model above: **continuous batching**
(requests join and leave the running batch every iteration), a **paged KV cache** with per-sequence
block tables, **prefix caching** (full blocks keyed by a hash chain of their tokens, shared with
reference counts), **admission control** (reject what can never fit, shed load past a queue bound),
**preemption by recompute** when the cache runs out, and **several replicas behind a load balancer**
(round-robin, least-loaded, prefix-affinity). Greedy outputs are tested to be identical to
`GPT.generate` under every scheduler configuration, including preemption and one-token blocks.
Design notes and the exact definitions of TTFT / ITL / fragmentation are in the module docstrings
(`dgpt_serving/engine.py`, `dgpt_serving/paged_cache.py`, `dgpt_serving/cluster.py`).

<!-- SERVING:START -->
Generated by `python benchmarks/report.py` from `benchmarks/results/serving-*.json`. Requests arrive as a Poisson process with heavy-tailed prompt and output lengths; the real model runs on the device named, and each iteration's measured time advances a virtual clock, so latencies are real compute plus queueing. Replicas are simulated as parallel devices.

**ritiks-macbook-pro-cpu** - Apple M6 - arm64, 12 logical CPUs, 24.0 GB RAM, Python 3.12.16, PyTorch 2.16.0, commit `0f9f227` (+local changes)

Model: 4 layers, width 128, 4 heads, context 128 tokens, random weights (throughput and latency do not depend on the weights). A server that handles one request at a time sustains 155.4 requests/s on this machine for the default request shape; offered loads below are multiples of that.

**Scheduling policy at 3x sequential capacity (466.2 req/s, 96 requests)**

| policy | finished | tok/s | TTFT p50 ms | TTFT p99 ms | ITL p50 ms | ITL p99 ms | e2e p99 ms | preempted |
|---|---|---|---|---|---|---|---|---|
| GPT.generate (the existing path), one at a time | 96 | 5065.0 | n/a | n/a | n/a | n/a | 274.9 | 0 |
| sequential (1 request at a time) | 96 | 3836.0 | 245.9 | 408.4 | 0.2 | 0.3 | 415.1 | 0 |
| static batching (8) | 96 | 7311.0 | 67.8 | 136.7 | 0.5 | 2.7 | 149.1 | 0 |
| continuous batching (8) | 96 | 10513.0 | 20.4 | 32.5 | 0.5 | 1.6 | 64.0 | 0 |
| continuous batching (16) | 96 | 11589.0 | 0.8 | 5.2 | 0.7 | 2.0 | 52.9 | 0 |

_Same requests and model in every row. ITL = gap between consecutive tokens of a request. The first row is the repository's existing GPT.generate called once per request; the second is the engine restricted to one request at a time, which isolates the engine's own overhead from the benefit of batching._

**Load sweep: offered load as a multiple of sequential capacity**

| load | policy | tok/s | TTFT p50 ms | TTFT p99 ms | ITL p99 ms | e2e p99 ms |
|---|---|---|---|---|---|---|
| 0.25x | static (8) | 1035.0 | 0.4 | 14.3 | 0.4 | 29.8 |
| 0.25x | continuous (8) | 1035.0 | 0.4 | 0.8 | 0.7 | 24.9 |
| 0.5x | static (8) | 2062.0 | 0.7 | 18.8 | 0.5 | 32.3 |
| 0.5x | continuous (8) | 2063.0 | 0.5 | 1.0 | 0.9 | 27.5 |
| 1x | static (8) | 4089.0 | 5.9 | 26.5 | 1.2 | 41.3 |
| 1x | continuous (8) | 4093.0 | 0.6 | 1.2 | 1.1 | 33.3 |
| 2x | static (8) | 7088.0 | 38.8 | 68.4 | 2.7 | 81.3 |
| 2x | continuous (8) | 8045.0 | 0.8 | 7.6 | 1.4 | 38.7 |
| 4x | static (8) | 7611.0 | 89.0 | 152.9 | 3.0 | 163.1 |
| 4x | continuous (8) | 10632.0 | 38.2 | 65.4 | 1.7 | 88.4 |

_Below capacity the policies are close; the gap opens as the queue builds._

**Paged vs contiguous KV cache, fixed budget of 1024 token slots**

| block size | blocks | mean running batch | internal fragmentation % | tok/s | TTFT p99 ms | preempted |
|---|---|---|---|---|---|---|
| 4 | 256 | 13.19 | 2.9 | 13433.0 | 117.1 | 56 |
| 8 | 128 | 12.72 | 6.7 | 13403.0 | 118.2 | 55 |
| 16 | 64 | 12.19 | 13.2 | 13331.0 | 120.7 | 57 |
| 32 | 32 | 11.52 | 23.8 | 13945.0 | 114.2 | 35 |
| 64 | 16 | 9.65 | 39.9 | 13226.0 | 129.4 | 15 |
| 128 (= contiguous: one block per sequence) | 8 | 6.71 | 63.8 | 11008.0 | 170.9 | 0 |

_A contiguous cache reserves a whole context per request, so memory (not compute) caps the batch. Internal fragmentation = allocated slots holding no token / allocated slots, averaged over iterations. Preemptions appear when the cache fills while sequences grow (the batch was admitted on prompt size alone). tok/s is one wall-clock run per row, so small differences between rows are timing noise; the running batch and fragmentation columns follow from the scheduling decisions._

**Prefix caching, 80% of requests share one of two 48-token system prompts**

| prefix cache | prompt tokens served from cache % | prompt tokens computed | tok/s | TTFT p50 ms | TTFT p99 ms |
|---|---|---|---|---|---|
| off | 0.0 | 4505 | 8642.0 | 1.3 | 23.4 |
| on | 86.3 | 617 | 8783.0 | 0.8 | 19.1 |

_A hit skips the model's work for the shared blocks (compare 'prompt tokens computed'). How much that shortens a request depends on how large prefill is next to decoding on the device; one run per row._

**Replicas behind a load balancer (offered load scales with replicas; 80% shared prefixes)**

| replicas | balancer | tok/s | TTFT p50 ms | TTFT p99 ms | prefix hit % | request imbalance (max/min) |
|---|---|---|---|---|---|---|
| 1 | - | 8862.0 | 0.7 | 16.2 | 84.2 | 1.0 |
| 2 | round_robin | 18693.0 | 0.8 | 14.0 | 84.1 | 1.0 |
| 2 | least_loaded | 18850.0 | 0.8 | 9.9 | 84.2 | 1.0 |
| 2 | prefix_affinity | 18686.0 | 1.0 | 20.8 | 85.4 | 1.11 |
| 4 | round_robin | 35044.0 | 0.7 | 17.2 | 83.4 | 1.0 |
| 4 | least_loaded | 36391.0 | 0.8 | 6.2 | 83.5 | 1.24 |
| 4 | prefix_affinity | 34611.0 | 1.7 | 18.9 | 82.8 | 1.69 |

_Replicas are simulated as parallel devices, each with its own clock. Every replica's cache is large enough to hold every shared prefix, so prefix_affinity has little hit rate to gain here and its hashing can unbalance the replicas (request imbalance column); one run per row._

_Not measured here: vLLM, Hugging Face `generate`, or any CUDA GPU. They need their own installs and a GPU, and this repository's model is a small from-scratch GPT rather than a checkpoint they can load. Run `python benchmarks/serving_bench.py` on a GPU to record that hardware's rows next to these._
<!-- SERVING:END -->

## Distributed performance model

`dgpt_perf/` predicts what DDP and FSDP will cost before running them, then the benchmark runs them and
reports the miss. **Communication**: all-reduce / all-gather / reduce-scatter are timed over message sizes
and fitted to `time = alpha + bytes / beta` per operation and world size, with a hold-out check on sizes the
fit never saw. **Step time**: measured single-process compute plus modelled collectives give lower and upper
bounds (communication fully hidden / not hidden at all); DDP and FSDP are then really run and the table says
whether each landed inside the bounds. **Memory**: weights, gradients and optimizer state per rank, tensor
by tensor (FSDP2 pads dim-0 shards), checked against the bytes each rank really holds. A naive model that
ignores that ranks on one chip contend for cores is shown next to the one that accounts for it.

<!-- PERFMODEL:START -->
Generated by `python benchmarks/report.py` from `benchmarks/results/perfmodel-*.json`. Inputs to the model (collective timings, single-process step time) are measured; its outputs are never adjusted to match the runs they are compared with, and each row says where the measurement landed and how far it missed.

**ritiks-macbook-pro-cpu** - Apple M6 - arm64, 12 logical CPUs, 24.0 GB RAM, Python 3.12.16, PyTorch 2.16.0, commit `0f9f227` (+local changes)

**Collective cost model: time = alpha + bytes / beta (one fit per operation and world size)**

| backend | world | operation | alpha (us) | beta (GB/s) | mean rel. error % | max rel. error % |
|---|---|---|---|---|---|---|
| Gloo (CPU) | 2 | all_reduce | 130.2 | 6.54 | 10.1 | 27.0 |
| Gloo (CPU) | 2 | all_gather | 69.1 | 9.5 | 12.7 | 33.7 |
| Gloo (CPU) | 2 | reduce_scatter | 125.3 | 5.18 | 10.4 | 39.5 |
| Gloo (CPU) | 4 | all_reduce | 420.3 | 3.23 | 6.1 | 58.5 |
| Gloo (CPU) | 4 | all_gather | 223.7 | 4.8 | 6.1 | 45.7 |
| Gloo (CPU) | 4 | reduce_scatter | 413.3 | 2.65 | 4.3 | 9.8 |

_Fitted to the median of repeated timings on message sizes from 1 KiB up; the bytes are the whole tensor (all-reduce: the tensor; all-gather: the gathered result; reduce-scatter: the input)._

**Hold-out check: fit on every other message size, predict the rest**

| backend | world | operation | fit points | held-out points | mean rel. error % | max rel. error % |
|---|---|---|---|---|---|---|
| Gloo (CPU) | 2 | all_reduce | 17 | 16 | 10.4 | 27.4 |
| Gloo (CPU) | 2 | all_gather | 17 | 16 | 12.4 | 31.8 |
| Gloo (CPU) | 2 | reduce_scatter | 17 | 16 | 9.0 | 26.1 |
| Gloo (CPU) | 4 | all_reduce | 17 | 16 | 5.0 | 18.0 |
| Gloo (CPU) | 4 | all_gather | 17 | 16 | 5.1 | 13.8 |
| Gloo (CPU) | 4 | reduce_scatter | 17 | 16 | 4.2 | 8.4 |

_Errors on points the fit never saw; a model that only memorised its inputs would fail here._

**Step time: predicted bounds vs measured (per-rank batch 8 sequences)**

| model | params | strategy | world | backend | 1-process compute ms | W-process compute ms (no comm) | modelled comm ms | lower bound ms | upper bound ms | measured ms | measured is | miss vs bounds % | midpoint error % | miss % if 1-process compute were used | excess over upper bound ms |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| tiny | 0.83M | DDP | 2 | Gloo (CPU) | 15.416 | 21.696 | 0.641 | 21.696 | 22.337 | 22.806 | above upper bound | 2.1 | -3.5 | 29.6 | 0.469 |
| tiny | 0.83M | FSDP | 2 | Gloo (CPU) | 15.416 | 21.696 | 2.577 | 21.696 | 24.274 | 35.821 | above upper bound | 32.2 | -35.8 | 49.8 | 11.547 |
| tiny | 0.83M | DDP | 4 | Gloo (CPU) | 16.906 | 31.483 | 1.453 | 31.483 | 32.936 | 37.73 | above upper bound | 12.7 | -14.6 | 51.3 | 4.794 |
| tiny | 0.83M | FSDP | 4 | Gloo (CPU) | 16.906 | 31.483 | 6.694 | 31.483 | 38.177 | 60.306 | above upper bound | 36.7 | -42.2 | 60.9 | 22.129 |
| small | 10.82M | DDP | 2 | Gloo (CPU) | 163.44 | 254.928 | 6.88 | 254.928 | 261.808 | 306.718 | above upper bound | 14.6 | -15.8 | 44.5 | 44.91 |
| small | 10.82M | FSDP | 2 | Gloo (CPU) | 163.44 | 254.928 | 19.159 | 254.928 | 274.087 | 350.503 | above upper bound | 21.8 | -24.5 | 47.9 | 76.416 |
| small | 10.82M | DDP | 4 | Gloo (CPU) | 182.303 | 521.16 | 14.237 | 521.16 | 535.397 | 573.947 | above upper bound | 6.7 | -8.0 | 65.8 | 38.55 |
| small | 10.82M | FSDP | 4 | Gloo (CPU) | 182.303 | 521.16 | 40.006 | 521.16 | 561.165 | 702.497 | above upper bound | 20.1 | -23.0 | 68.4 | 141.332 |

_Bounds use the W-process compute time: W processes each training their own copy with no communication, so the cores and memory bandwidth are shared exactly as in the real run. The 1-process figure (an idle chip) is what a naive model would use; its miss is the last column. lower/upper = communication fully hidden / not hidden at all (DDP can hide it only behind backward, FSDP behind all compute). 'miss vs bounds' is 0 inside the bounds, otherwise the distance to the nearer bound as a share of the measurement; 'midpoint error' is signed (positive = the midpoint over-predicts). On GPUs the two compute columns should agree; on CPU they differ because ranks share a chip._

**Which strategy is faster: model vs measurement**

| model | world | FSDP collectives/step | DDP midpoint ms | FSDP midpoint ms | model picks | DDP measured ms | FSDP measured ms | measured faster | model right? | FSDP time beyond its upper bound, per collective ms |
|---|---|---|---|---|---|---|---|---|---|---|
| tiny | 2 | 14 | 22.017 | 22.985 | DDP | 22.806 | 35.821 | DDP | yes | 0.825 |
| tiny | 4 | 14 | 32.209 | 34.83 | DDP | 37.73 | 60.306 | DDP | yes | 1.581 |
| small | 2 | 20 | 258.368 | 264.508 | DDP | 306.718 | 350.503 | DDP | yes | 3.821 |
| small | 4 | 20 | 528.278 | 541.162 | DDP | 573.947 | 702.497 | DDP | yes | 7.067 |

_The last column is what the model does not explain about FSDP: its measured step minus the upper bound, spread over its collectives (Python-side unshard/reshard work, parameter copies, hooks)._

**Per-rank memory: model vs measured**

| model | strategy | world | measured weights+grads+optimizer MiB | model MiB | model error % | naive 16P/world MiB (error) | model peak MiB | measured peak MiB | peak error % |
|---|---|---|---|---|---|---|---|---|---|
| tiny | DDP | 2 | 12.73 | 12.73 | 0.0 | n/a | 50.66 | n/a (CPU: no allocator peak) | n/a |
| tiny | FSDP | 2 | 6.37 | 6.37 | 0.0 | 6.37 (0.0%) | 42.79 | n/a (CPU: no allocator peak) | n/a |
| tiny | DDP | 4 | 12.73 | 12.73 | 0.0 | n/a | 50.66 | n/a (CPU: no allocator peak) | n/a |
| tiny | FSDP | 4 | 3.18 | 3.18 | 0.0 | 3.18 (0.0%) | 39.6 | n/a (CPU: no allocator peak) | n/a |
| small | DDP | 2 | 165.09 | 165.09 | 0.0 | n/a | 513.87 | n/a (CPU: no allocator peak) | n/a |
| small | FSDP | 2 | 82.55 | 82.55 | 0.0 | 82.55 (0.0%) | 404.24 | n/a (CPU: no allocator peak) | n/a |
| small | DDP | 4 | 165.09 | 165.09 | 0.0 | n/a | 513.87 | n/a (CPU: no allocator peak) | n/a |
| small | FSDP | 4 | 41.27 | 41.27 | 0.0 | 41.27 (0.0%) | 362.97 | n/a (CPU: no allocator peak) | n/a |
| tiny | FSDP | 3 | 4.26 | 4.26 | 0.0 | 4.24 (-0.4%) | 40.68 | n/a (CPU: no allocator peak) | n/a |

_Measured = bytes of the local shard of every parameter, gradient and AdamW moment after training steps (largest rank). Peak (activations + transient unsharded blocks) can only be measured through a CUDA allocator, so on CPU it is a prediction without a check._

_Not measured here: NCCL on GPUs. Everything above ran with Gloo on CPU processes that share one chip, so communication and compute compete for the same cores. The memory-peak column has no measured side without a CUDA allocator. Run `python benchmarks/perfmodel_bench.py` on a machine with 2+ GPUs (or `bash scripts/gpu_verify.sh` there) to record those rows._
<!-- PERFMODEL:END -->

## Fault tolerance

`dgpt_ft/` runs DDP training under a supervisor and breaks it on purpose: a rank is killed, raises, hangs
before the gradient all-reduce, or dies in the middle of writing a checkpoint. **Detection** is by process
exit, by per-rank heartbeats (the rank that made the least progress is named as the culprit), or, as a
backstop, by the collective timeout. **Recovery** restarts every rank from the newest *committed* checkpoint
(each checkpoint is a directory made visible by one atomic rename, so a crash mid-save can never expose a
half-written one). Training data is a pure function of `(seed, step, rank)`, so the restarted job should
reproduce the uninterrupted loss curve; the benchmark compares them step by step. **Stragglers**: each rank
reports its forward time (the only phase with no collective in it) and a leave-one-out detector flags a rank
that stays slower than its peers.

<!-- FT:START -->
Generated by `python benchmarks/report.py` from `benchmarks/results/ft-*.json`. Every failure below was injected into a real multi-process training job and recovered by the supervisor; the numbers are measured, not simulated.

**ritiks-macbook-pro-cpu** - Apple M6 - arm64, 12 logical CPUs, 24.0 GB RAM, Python 3.12.16, PyTorch 2.16.0, commit `0f9f227` (+local changes)

Job: 2-rank DDP, 60 steps, a 2-layer / width-64 GPT on a synthetic corpus (loss 3.461 to 1.175), checkpoint every 10 steps (a write takes 2.8 ms). Uninterrupted wall time 2.8 s.

**Failure injection into a 2-rank DDP job (60 steps, checkpoint every 10)**

| scenario | injected fault | detected by | detection latency s | resumed at step | steps recomputed | detect -> first step of restart s | restarts | job wall s | max \|loss diff\| vs uninterrupted | identical curve |
|---|---|---|---|---|---|---|---|---|---|---|
| rank killed | SIGKILL rank 1 at step 33 | process exit | 0.057 | 30 | 3 | 2.527 | 1 | 5.381 | 0.0e+00 | yes, exactly |
| rank raises | exception in rank 0 at step 33 | process exit | 0.211 | 30 | 3 | 2.516 | 1 | 5.505 | 0.0e+00 | yes, exactly |
| rank hangs (heartbeat) | rank 1 stops before backward at step 33 | heartbeat timeout | 3.005 | 30 | 3 | 2.54 | 1 | 8.358 | 0.0e+00 | yes, exactly |
| rank hangs (timeout backstop) | same, heartbeats off, collective timeout 8 s | collective timeout (a peer's error) | 8.219 | 30 | 3 | 2.503 | 1 | 13.507 | 0.0e+00 | yes, exactly |
| killed while checkpointing | rank 0 dies between the two files of the step-39 checkpoint | process exit | 0.025 | 30 | 10 | 2.502 | 1 | 5.337 | 0.0e+00 | yes, exactly |
| two failures | kill rank 1 at step 15, kill rank 0 at step 55 of the restarted run | process exit | 0.054 | 10 | 10 | 2.502 | 2 | 7.928 | 0.0e+00 | yes, exactly |
| rank killed, 3 ranks | SIGKILL rank 2 at step 33 (own 3-rank baseline) | process exit | 0.054 | 30 | 3 | 2.901 | 1 | 6.799 | 2.4e-07 | to float rounding (< 1e-6) |

_Detection latency is measured from the instant the fault fired. 'Steps recomputed' is work the failed attempt had done after its last committed checkpoint. 'Identical curve' compares the per-step global loss of the finished job with an uninterrupted run (data is a function of step and rank; weights and optimizer state come from the checkpoint). With 3 ranks the curves agree to float rounding rather than exactly. Probable cause, not isolated by an experiment: float addition is not associative, a 3-rank ring all-reduce adds in an order that depends on where each element sits in the gradient buffer, and DDP lays that buffer out differently in the first iteration after a restart; a 2-rank sum is commutative, so it is unaffected._

**Checkpoint interval vs work lost to one failure at step 33**

| checkpoint every N steps | write time ms (median) | checkpoints written | resumed at step | steps recomputed | identical curve |
|---|---|---|---|---|---|
| 5 | 2.981 | 12 | 30 | 3 | yes, exactly |
| 10 | 2.979 | 6 | 30 | 3 | yes, exactly |
| 20 | 2.703 | 3 | 20 | 13 | yes, exactly |

_A shorter interval loses less work per failure and pays the write time more often._

**Straggler telemetry (per-rank forward time, leave-one-out median, threshold 1.5x for 3 steps)**

| injected | normal forward ms (median) | slow rank's forward ms (median over the window) | flagged rank | steps from onset to flag | recovered at step | alarms in the uninterrupted baseline | restarts |
|---|---|---|---|---|---|---|---|
| rank 1 +60 ms/step, steps 20-35 | 0.506 | 71.356 | 1 | 3 | 38 | 0 | 0 |

_Forward time is used because it contains no collective: step time as a whole is the same on every rank, since fast ranks wait for the slow one inside the gradient all-reduce. 'Steps from onset to flag' counts the first slow step as 1._

_Not measured here: GPU/NCCL jobs (a hung NCCL collective is detected by NCCL's own watchdog and timeout settings, which differ from the Gloo timeout used above). Run `python benchmarks/ft_bench.py` on a machine with 2+ GPUs to record them._
<!-- FT:END -->

## RL post-training loop

`dgpt_rl/` ties the pieces together: **rollout workers** (model replicas driven by the continuous-batching
engine) generate completions for a task with a checkable answer (adding two numbers, or copying a string
whose length is heavy-tailed); a **learner** (optionally DDP) applies a PPO-style policy-gradient update with
a group-mean baseline; **new weights are pushed back** to the workers through shared memory. The study
compares **synchronous** updates (every update on fresh samples, workers and learner take turns) with
**asynchronous** ones (workers never wait; stale samples are corrected by the PPO ratio and dropped past a
staleness bound), and measures utilization of each side, the cost of a slow worker, the cost of weight
sync, and what **length-aware** dispatch and learner batching buy.

The method, the correctness checks and what was *not* measured for the serving, performance-model,
fault-tolerance and RL studies are written up (without numbers) in
[`docs/SYSTEMS_STUDIES.md`](docs/SYSTEMS_STUDIES.md).

<!-- RL:START -->
Generated by `python benchmarks/report.py` from `benchmarks/results/rl-*.json`. All rows are real processes: rollouts from the continuous-batching engine, a PPO-style learner, weights moved through shared memory.

**ritiks-macbook-pro-cpu** - Apple M6 - arm64, 12 logical CPUs, 24.0 GB RAM, Python 3.12.16, PyTorch 2.16.0, commit `0f9f227` (+local changes)

Setup: 3 rollout worker processes (1 thread each) + 1 learner; 64 prompts x 8 samples per update; timing rows are the median of 3 repeat(s).

**Learning check: greedy accuracy on 400 held-out addition problems before and after RL (3 seeds)**

| seed | mode | accuracy before % | accuracy after % | change (points) | sampled reward, first 10 updates % | sampled reward, last 10 updates % | seconds to +5 points | training wall s | mean staleness (versions) |
|---|---|---|---|---|---|---|---|---|---|
| 0 | sync | 52.0 | 58.0 | 6.0 | 45.4 | 55.5 | 2.22 | 5.9 | 0.0 |
| 0 | async | 52.0 | 58.5 | 6.5 | 45.3 | 55.9 | 1.25 | 4.7 | 0.99 |
| 1 | sync | 32.0 | 44.0 | 12.0 | 24.6 | 33.0 | 0.75 | 6.0 | 0.0 |
| 1 | async | 32.0 | 44.5 | 12.5 | 24.4 | 34.0 | 0.65 | 4.7 | 0.99 |
| 2 | sync | 45.5 | 50.7 | 5.2 | 40.2 | 47.5 | 3.73 | 6.0 | 0.0 |
| 2 | async | 45.5 | 51.7 | 6.2 | 40.6 | 47.5 | 1.18 | 4.6 | 0.99 |
| mean | sync |  |  | 7.7 |  |  |  |  |  |
| mean | async |  |  | 8.4 |  |  |  |  |  |

_Same warm-started model and held-out set for both modes; sampling noise on 400 problems is about 2.5 points, so changes of a few points are suggestive and consistent signs across seeds are the evidence. 'Sampled reward' is the training batches' mean reward at temperature 1._

**Sync vs async on a heavy-tailed task (3 rollout workers, 1 learner, 40 updates)**

| configuration | samples/s generated | updates/s | worker busy % | learner busy % | learner waiting % | staleness mean | staleness max | stale samples dropped % |
|---|---|---|---|---|---|---|---|---|
| sync | 5396.0 | 10.54 | 41.0 | 31.0 | 68.0 | 0.0 | 0 | 0.0 |
| async, max staleness 1 | 6824.0 | 12.97 | 68.0 | 63.0 | 34.0 | 0.93 | 1 | 2.1 |
| async, max staleness 2 | 6744.0 | 13.17 | 69.0 | 65.0 | 31.0 | 0.96 | 2 | 0.0 |
| async, max staleness 4 | 6958.0 | 13.59 | 69.0 | 64.0 | 32.0 | 0.97 | 2 | 0.0 |

_Copy task: rollouts are 1-4 tokens for most prompts and 12-20 for 15%. Completion length across the run: median 4, p90 15, p99 21, longest 24 tokens. Sync: the learner waits for the slowest worker, the workers wait for the update. Async: workers keep generating on the weights they last loaded; samples older than the staleness bound are dropped._

**A slow rollout worker (synthetic: every engine step of worker 0 takes 3x as long)**

| configuration | samples/s generated | updates/s | worker busy % | learner busy % | learner waiting % | staleness mean | staleness max | stale samples dropped % |
|---|---|---|---|---|---|---|---|---|
| sync, all workers equal | 5396.0 | 10.54 | 41.0 | 31.0 | 68.0 | 0.0 | 0 | 0.0 |
| sync, worker 0 is 3x slower | 2591.0 | 5.06 | 33.0 | 17.0 | 83.0 | 0.0 | 0 | 0.0 |
| async (staleness 2), worker 0 is 3x slower | 5903.0 | 11.44 | 72.0 | 53.0 | 43.0 | 0.85 | 2 | 0.6 |

_Sync waits for the slow worker every update; async lets the fast workers keep producing and the slow worker's samples arrive staler. The slowdown is injected with a sleep, not a real slow device._

**Where prompts go: round-robin vs length-aware (longest predicted answer first, onto the least-loaded worker)**

| dispatch | samples/s generated | updates/s | tail idle % (1 - mean/max worker time) | rollout batch occupancy % | worker busy % |
|---|---|---|---|---|---|
| round_robin | 5400.0 | 10.55 | 3.0 | 25.0 | 41.0 |
| length_aware | 5276.0 | 10.31 | 2.0 | 26.0 | 39.0 |

_The predicted length is the length of the correct answer, known from the prompt; sampled completions can still run longer. Occupancy = share of a job's requests still generating, averaged over engine iterations: low values mean a few long rollouts run alone at the end of a job._

**Learner micro-batching: sorting samples by length before chunking**

| micro-batches | padding % of processed positions | learner update ms | updates/s |
|---|---|---|---|
| arrival order (shuffled) | 73.4 | 82.2 | 6.79 |
| length-aware (sorted) | 9.9 | 30.9 | 10.39 |

_Micro-batches of 32 sequences; padding is positions computed for PAD tokens. The gradient is identical either way (tested), only the cost differs._

**Weight sync cost (shared-memory copy: learner publishes, each worker loads before its next job)**

| model | weights MiB | rollout workers | publish ms | worker load ms (per job) | worker wait for the lock ms | iteration ms | publish + load as % of an iteration |
|---|---|---|---|---|---|---|---|
| 2 layers x 64 | 0.40 | 2 | 0.03 | 0.25 | 0.07 | 201.0 | 0.14 |
| 2 layers x 64 | 0.40 | 4 | 0.03 | 0.48 | 0.26 | 125.0 | 0.41 |
| 4 layers x 128 | 3.06 | 2 | 0.14 | 0.51 | 0.16 | 498.0 | 0.14 |
| 4 layers x 128 | 3.06 | 4 | 0.15 | 1.01 | 0.56 | 372.0 | 0.32 |
| 6 layers x 256 | 18.15 | 2 | 0.48 | 1.29 | 0.41 | 941.0 | 0.19 |
| 6 layers x 256 | 18.15 | 4 | 0.48 | 2.45 | 1.39 | 797.0 | 0.37 |

_Same-host copy bandwidth is the floor. Across machines this becomes a network broadcast (NCCL or a parameter server) whose cost scales with weights MiB / link bandwidth; that is not measured here._

**Learner as DDP (gloo): 1 rank with 2 threads vs 2 ranks with 1 thread each**

| learner ranks | threads per rank | update ms | updates/s | learner busy % | accuracy after % |
|---|---|---|---|---|---|
| 1 | 2 | 23.4 | 13.11 | 31.0 | 57.5 |
| 2 | 1 | 20.2 | 13.28 | 27.0 | 57.5 |

_Each rank trains its length-sorted share of the batch; the gradient equals the single-process one (tested, dgpt_rl/check.py). The total thread count is held equal._

_Not measured here: GPU rollout or learner utilization, NCCL or network weight broadcast, a learner sharded with FSDP, and an LLM-scale model. Utilization above is CPU-busy time of small processes sharing one chip; the structure of the effects (idle time from synchronisation, tail rollouts, staleness) is what transfers, not the absolute levels._
<!-- RL:END -->

## Distributed training

```bash
# real clusters / GPU boxes
torchrun --standalone --nproc_per_node=2 dgpt_dist/ddp_train.py  --data data/input.txt --config configs/distributed.yaml
torchrun --standalone --nproc_per_node=2 dgpt_dist/fsdp_train.py --data data/input.txt --config configs/distributed.yaml --activation-checkpointing

# no torchrun / no GPU (macOS, CI): same code, local processes, Gloo
python dgpt_dist/launch_local.py --nproc 2 --strategy ddp  --data data/input.txt --config configs/tiny.yaml --max-steps 200
python dgpt_dist/verify_equivalence.py --strategy fsdp --world 2 --accum 2
```

> `torchrun --standalone` can hang on macOS (c10d rendezvous retries an IPv6 lookup); use
> `launch_local.py` there. SLURM: `sbatch slurm/single_node.slurm` (`STRATEGY=fsdp` for FSDP2).

## Custom CUDA kernels

Needs an NVIDIA GPU and `nvcc`; they JIT-build on first use and fall back to PyTorch anywhere else.

```bash
python -c "from dgpt_kernels import ops; print(ops.kernels_available(), ops.load_error())"
python benchmarks/run_all.py --suites kernels
```

The package is named `dgpt_kernels` (it was `cuda`, which collides with NVIDIA's `cuda-python`
package). Only the forward pass is a kernel; the RMSNorm backward is the analytic gradient in
PyTorch, verified against autograd with `torch.autograd.gradcheck`.

## Benchmarks and monitoring

```bash
python benchmarks/run_all.py                  # all suites -> benchmarks/results/<host>-<device>.json
python scripts/verify_all.py                  # pytest + DDP/FSDP equivalence -> verification-*.json
python scripts/run_study.py --steps 1500      # multi-seed ablations + n-gram baselines
python benchmarks/report.py                   # regenerates RESULTS.md, this README's results block, webapp evidence
python monitoring/gpu_monitor.py --interval 2
```

## Inference API

```bash
CHECKPOINT=checkpoints/ckpt.pt uvicorn inference.api:app --host 0.0.0.0 --port 8000
```

`GET /health` · `POST /generate` · `POST /generate_batch` · `POST /reload`.
Checkpoints load with `torch.load(weights_only=True)`; `/reload` is confined to the startup
checkpoint's directory. `use_cache=false` disables the KV cache for comparison.

## Interactive web app

```bash
python -m http.server 3000 --directory webapp      # then open http://localhost:3000
```

The "measured" cards are filled from `webapp/evidence.json`, generated from the recorded results.

## Repository layout

```
configs/        tiny / single-GPU / distributed YAML configs
src/            model, train loop, engine (shared step), parallel (DDP/FSDP2), checkpoints, dataset, tokenizer
dgpt_dist/      ddp_train, fsdp_train, launch_local, verify_equivalence
dgpt_serving/   paged KV cache, continuous-batching engine, load balancer, workload generator
dgpt_perf/      collective alpha-beta fits, DDP/FSDP step-time and memory model, measurement workers
dgpt_ft/        fault injection, supervisor (detect + restart), atomic checkpoints, straggler telemetry
dgpt_rl/        RL post-training: task, PPO loss, rollout workers, weight store, sync/async learner loop
dgpt_kernels/   CUDA kernels + PyTorch bindings + differentiable ops with fallback
benchmarks/     run_all (suites), report (-> RESULTS.md), results/*.json (recorded evidence)
scripts/        prepare_data, verify_all, run_study, gpu_verify.sh
inference/      FastAPI service        monitoring/  metrics logger + GPU monitor
slurm/          cluster jobs           webapp/      portfolio frontend        docs/  GPU guide, studies write-up
huggingface_space/  CPU demo           tests/       model, KV cache, kernels, engine, train, API, repo health
```

## License

MIT
