# Getting real GPU results

Everything that does not need an NVIDIA GPU is already verified and recorded in
[`benchmarks/RESULTS.md`](../benchmarks/RESULTS.md). Four claims can only be verified on GPUs:

| Claim | What proves it | Needs |
|---|---|---|
| Custom RMSNorm / vector-add kernels compile and are correct | `tests/test_cuda_kernels.py` (GPU tests) + `kernels` suite (error vs PyTorch) | 1 GPU + `nvcc` |
| The "optimized" kernel is actually faster, and how close to bandwidth peak | `kernels` suite: ms and effective GB/s vs naive, eager, `torch.compile` | 1 GPU |
| NCCL DDP / FSDP2 equal single-GPU training | `dgpt_dist/verify_equivalence.py --backend nccl` (run by `verify_all.py`) | 2+ GPUs |
| FSDP saves memory; DDP scales | `memory` and `scaling` suites; torchrun runs write `summary.json` with `peak_gpu_mem_mb`, tokens/s, MFU | 2+ GPUs |

Four further studies have been built and measured on CPU only; each has a GPU/NCCL counterpart that is **not yet recorded**:

| Study | Script | What a GPU run adds |
|---|---|---|
| Serving engine: continuous batching, paged KV cache, prefix cache, replicas | `benchmarks/serving_bench.py` | CUDA numbers for the same tables; a vLLM / Hugging Face `generate` comparison needs its own install and a loadable checkpoint and is not in the script |
| Collective cost model and DDP-vs-FSDP step/memory prediction | `benchmarks/perfmodel_bench.py` | NCCL fits; the measured peak-memory column (CPU has no allocator peak); the prediction error on real GPUs (2+ GPUs; `gpu_verify.sh` runs it when it finds them) |
| Fault injection, restart from checkpoint, straggler telemetry | `benchmarks/ft_bench.py` | NCCL hangs are detected by NCCL's own watchdog, not the Gloo timeout used on CPU (2+ GPUs; run by `gpu_verify.sh`) |
| RL post-training loop (rollout workers, learner, weight sync) | `benchmarks/rl_bench.py` | GPU utilization of rollout and learner sides; run it by hand, it is CPU-process based today |

One command produces all of the GPU evidence:

```bash
git clone https://github.com/Ritik7nehra/DistributedGPT-CUDA-Optimized-Distributed-LLM-Training-Engine.git
cd DistributedGPT-CUDA-Optimized-Distributed-LLM-Training-Engine
bash scripts/gpu_verify.sh
```

It writes `gpu_evidence_<gpu>-x<n>.tgz` (JSON results, regenerated `RESULTS.md`, run summaries).
Copy the `benchmarks/results/*.json` files into your checkout, run `python benchmarks/report.py`,
commit. A failing step is recorded, not hidden: a kernel that fails to compile shows up in the
`kernels` suite as an error with the compiler message.

## Where to run it

**Kaggle (free, 2x T4 - enough for every claim above).** New notebook -> Settings -> Accelerator
*GPU T4 x2*, Internet *On*, then:

```python
!git clone https://github.com/Ritik7nehra/DistributedGPT-CUDA-Optimized-Distributed-LLM-Training-Engine.git
%cd DistributedGPT-CUDA-Optimized-Distributed-LLM-Training-Engine
!bash scripts/gpu_verify.sh
```

Download `gpu_evidence_*.tgz` from the output panel.

**Google Colab.** Runtime -> T4 GPU (single GPU: kernels, training, MFU; the 2-GPU rows are
skipped and say so). Open `notebooks/colab_gpu_verify.ipynb` in Colab (File -> Upload notebook,
or open it from GitHub), set the runtime to T4 GPU and Run all; it compiles the kernels first, runs
`scripts/gpu_verify.sh`, and downloads the evidence bundle.

**AWS / Lambda / any cloud.** `g4dn.xlarge` (1x T4) or `g5.12xlarge` (4x A10G) with a Deep
Learning AMI (CUDA toolkit preinstalled); run the clone + script above. Stop the instance when
finished - expect tens of minutes (not yet measured on a GPU).

**University cluster.** `sbatch slurm/single_node.slurm` / `slurm/multi_node.slurm` for the
training runs; run `scripts/gpu_verify.sh` inside an interactive allocation for the full battery.

## Reading the numbers

* **MFU** = achieved model FLOPs / published peak (A100 312, H100 989, T4 65, L4 121 TFLOPS dense).
  Small models on big GPUs score low; that is expected, not a bug. Use `--peak-tflops` for other GPUs.
* **GB/s** for the norm kernels is `(bytes read + written) / time`. Compare with the GPU's peak
  memory bandwidth (T4 320 GB/s, A10G 600, A100 1555-2039). A memory-bound kernel at 70-85% of peak is good.
* **Scaling efficiency** = tokens/s at N GPUs / (N x tokens/s at 1 GPU). Tiny models are
  communication-bound; use `--sizes`/`configs/distributed.yaml` to see realistic efficiency.
