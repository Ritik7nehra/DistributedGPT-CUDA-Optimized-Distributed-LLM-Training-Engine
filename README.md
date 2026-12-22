# DistributedGPT — CUDA-Optimized Distributed LLM Training Engine

[![CI](https://github.com/Ritik7nehra/DistributedGPT-CUDA-Optimized-Distributed-LLM-Training-Engine/actions/workflows/ci.yml/badge.svg)](https://github.com/Ritik7nehra/DistributedGPT-CUDA-Optimized-Distributed-LLM-Training-Engine/actions/workflows/ci.yml)

A from-scratch GPT training engine covering the systems stack end to end: a small PyTorch
Transformer, DDP and FSDP2 training, custom CUDA kernels, benchmarks, SLURM jobs and a
KV-cache inference service. **Every claim here is backed by a test or a recorded measurement —
and what could not be measured is stated, not estimated.**

## Verified results

<!-- RESULTS:START -->
Recorded on: **Apple M6 (MPS GPU)** (PyTorch 2.16.0, commit `d08db83`); **Apple M6** (PyTorch 2.16.0, commit `d08db83`); **Tesla T4** (PyTorch 2.14.1+cu130, commit `5aebe52`). Each row names the hardware it was measured on; full tables are in [`benchmarks/RESULTS.md`](benchmarks/RESULTS.md).

| Area | Result |
|---|---|
| Test suite | **128 passed**, 0 failed, 9 skipped (skipped = GPU-only tests) |
| DDP / FSDP2 = single process | max parameter difference **7.5e-09** over 5 configurations (up to 4 ranks, with gradient accumulation; gloo) |
| Language-model quality | val loss **2.111 +- 0.008** nats/char (3.05 bits/char, 3 seeds, 1500 steps) vs unigram 3.19 and bigram 2.47 |
| KV-cache decoding (CPU) | **1.57x - 9.8x** vs recomputing, output identical in 6/6 configurations (Apple M6) |
| KV-cache decoding (GPU) | **0.67x - 2.2x** vs recomputing, output identical in 6/6 configurations (Tesla T4) - **slower than recomputing in some configurations** (see the decode table in RESULTS.md) |
| SDPA attention (cpu) | 1.1x vs explicit softmax at T=512; max |diff| 2.1e-07 |
| SDPA attention (mps) | 1.2x vs explicit softmax at T=512; max |diff| 2.4e-07 |
| SDPA attention (cuda) | 1.46x vs explicit softmax at T=512; max |diff| 3.0e-07 |
| Training throughput (cpu) | 10,112 tokens/s (small model, Apple M6) |
| bf16 autocast matmul (cpu) | 435x **slower** (so AMP is off on CPU) |
| Training throughput (mps) | 41,849 tokens/s (small model, Apple M6 (MPS GPU)) |
| bf16 autocast matmul (mps) | 3.3x faster than fp32 |
| bf16 autocast matmul (cuda) | 1.8x **slower** than fp32 (this GPU has no native bf16); fp16 autocast is 5.1x faster, which train.py now selects |
| Custom CUDA RMSNorm kernel | **2.9x - 3.7x** faster than PyTorch eager across 3 shapes (best 246 GB/s = 77% of the 320 GB/s peak, fp32, max |err| 1e-06, Tesla T4); **0.81x - 1.06x** vs `torch.compile` (>1 = kernel faster); forward pass only |
| Single-GPU training run (cuda) | 29,556 tokens/s, MFU 3.2%, 10.8M params, 1000 steps, val loss 1.650 (bf16 autocast, Tesla T4) |
<!-- RESULTS:END -->

Full tables, methodology and hardware: [`benchmarks/RESULTS.md`](benchmarks/RESULTS.md).
**What the first NVIDIA run (one Tesla T4, Colab) did and did not cover.** It built and timed the
custom CUDA kernel and measured attention, decoding and a 1000-step training run. Three things in
it were not usable and have since been fixed in code (a re-run is needed to record them): the
GPU pytest + equivalence step crashed on a package-name clash with dask's `distributed`
(our folder is now `dgpt_dist`), one out-of-memory variant discarded the whole training-step
suite, and training used emulated bf16, which is slower than fp32 on a T4 (it now picks fp16 on
GPUs without native bf16). **Still not measured:** NCCL scaling and FSDP memory savings (they
need 2+ GPUs). One command records everything: `bash scripts/gpu_verify.sh`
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
dgpt_kernels/   CUDA kernels + PyTorch bindings + differentiable ops with fallback
benchmarks/     run_all (suites), report (-> RESULTS.md), results/*.json (recorded evidence)
scripts/        prepare_data, verify_all, run_study, gpu_verify.sh
inference/      FastAPI service        monitoring/  metrics logger + GPU monitor
slurm/          cluster jobs           webapp/      portfolio frontend        docs/  GPU verification guide
huggingface_space/  CPU demo           tests/       model, KV cache, kernels, engine, train, API, repo health
```

## License

MIT
