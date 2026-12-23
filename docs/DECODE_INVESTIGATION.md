# Why is KV-cache decoding slower than recomputing on a T4?

An investigation written in the order it was done: observation, hypotheses with predictions made
*before* the measurement, tools, how to read the outcome, results. Numbers are never typed here:
they live in [`benchmarks/RESULTS.md`](../benchmarks/RESULTS.md) (generated from
`benchmarks/results/*.json`) and in the README's CUDA section.

## 1. Observation (already recorded)

The first Tesla T4 run showed that the KV cache, which is a clear win on a CPU, is *not* a win on
that GPU at batch 1: slower than recomputing the whole prefix in several configurations.
"Decode vs the bandwidth floor" in `RESULTS.md` puts the same rows next to the lowest time the
hardware could possibly take for them (`src/roofline.py`: bytes moved / memory bandwidth). Two facts
fall out of that table without any new measurement:

* a decode step has 0.5-3 FLOPs per byte against a T4 ridge point of ~25, so it is deep on the
  memory-bound side and the floor is just `bytes / 320 GB/s`;
* the measured step time is a few milliseconds and barely moves while the floor changes by more
  than an order of magnitude (model size and batch change the bytes a lot, the time very little).

Time that does not follow the work is not spent doing the work. Something in front of the GPU sets it.

## 2. Hypotheses and what each one predicts

| | Hypothesis | If true, the profile shows | If true, the graph variant shows |
|---|---|---|---|
| H1 | **Host-bound.** A step issues hundreds of tiny kernels from Python; the GPU waits for the next launch. | hundreds of host launches per step, GPU idle for most of the step, per-kernel durations of a few microseconds | a large speedup (the whole step becomes one launch) at batch 1 |
| H2 | **GPU-bound by something unexpected**, e.g. `torch.cat` re-copying the whole cache every layer, or a poor attention kernel choice at q-length 1. | GPU busy for most of the step; copy/cat kernels at the top of the kernel list | little or no speedup |
| H3 | **Context-dependent overhead.** The dynamic path gets slower as the sequence grows (cache growth, allocator). | dynamic ms/step rises with context while static does not | the gap grows with context |

Predictions written down before the run, so the result cannot be bent to fit afterwards:

* **static cache (eager)** should be about the same as the dynamic cache or slightly slower: it issues
  *more* small ops (position gather, mask build, `index_copy_`), so on a launch-bound GPU it cannot win
  by itself. If it does win clearly, H1 is incomplete (allocation was part of the cost).
* **static cache + CUDA graph** is the experiment that separates H1 from H2. It leaves the GPU work
  unchanged (it even does *more*: attention covers the whole buffer) and removes the launches.

## 3. Tools

| Question | Tool | Output |
|---|---|---|
| How far is a step from the hardware limit? | `src/roofline.py` | floor ms/step, memory- vs compute-bound |
| Does removing launch overhead help? | `StaticDecoder` in `src/static_decode.py`, benchmark suite `decode_overhead` | tok/s of dynamic / static / static+graph, graph/floor ratio, identical-output check |
| Where does one step's time go? | `scripts/profile_decode.py` | host launches per step, device ops per step, GPU busy ms and idle share, top kernels (add `--trace` for a Perfetto/Chrome trace under `runs/<label>/profile/`) |

Reproduce on a GPU:

```bash
python benchmarks/run_all.py --suites decode decode_overhead --label my-gpu
python scripts/profile_decode.py --size small --batch 1 --new 64 --label my-gpu --trace
python benchmarks/report.py
```

`bash scripts/gpu_verify.sh` (and the Colab notebook) run all of this.

## 4. How to read the outcome

| Outcome | Conclusion |
|---|---|
| graph is >= ~2x faster than dynamic at batch 1, profile shows GPU mostly idle | H1 confirmed: decode here is host-bound. The product answer is to remove launches (CUDA graphs, fusion), not to optimize kernels. |
| graph is ~1x, profile shows GPU busy | H1 rejected. Read the top-kernel list; the cost is on the device. |
| graph helps at batch 1 but the gap closes at batch 8 | consistent with H1: more work per launch hides the launch cost. |
| graph/floor is still far above 1 after the graph | the step is no longer launch-bound but is not at the bandwidth limit either: look at kernel efficiency (tiny GEMMs, attention over the padded buffer) next. |
| outputs not identical | the static decoder is wrong; nothing else in the table counts until that is fixed. |

## 5. Results

Recorded on a Tesla T4 (Colab, one GPU, 2 host vCPUs), repo commit `0f9f227`: the `decode_overhead` suite and the
profile are in [`benchmarks/RESULTS.md`](../benchmarks/RESULTS.md) section 5 and the README CUDA section; the raw
profile, including the top-kernel list per variant, is `benchmarks/results/profile-tesla-t4-x1.json`. Every
variant's output was token-for-token identical to the dynamic cache, so the speed comparison is valid.

**H1 (host-bound): supported.** Both eager variants leave the GPU idle for most of each step. Adding the CUDA graph
removes almost all host launches while the device executes the *same* ops (the device-op column does not
change), and the step gets several times faster at batch 1 for both model sizes. The time was going into issuing
the work, not doing it.

**H2 (GPU-bound by cat/copy or a bad attention choice): rejected as the main cost.** If it were true the graph
could not have helped, because it does not touch the device work. Copy/cat kernels are in the kernel list but near the
bottom of it. One part of the H2 idea survives in a smaller form (see "what the data does not explain").

**H3 (overhead grows with context): suggestive, not tested.** The suite uses two output lengths only. For both models the
dynamic path's `ms/step` is *higher* at the longer length, although the one-off prefill spread over more tokens pushes it
the other way, while the graph variant's `ms/step` falls as the prefill amortises. That is the direction H3 predicts, but one
pair of points from one run is a hint. A real test is a context-length sweep at fixed batch; it has not been run.

**Predictions against outcome**

| Prediction written before the run | Outcome |
|---|---|
| static cache (eager) is about the same as dynamic or slightly slower | held: no consistent tok/s difference in the decode table (some rows a little faster, some a little slower), and slower per step in the profile (more small ops, attention over the whole buffer) |
| graph variant gives a large speedup at batch 1 | held, for both models |
| "hundreds" of host launches per step | overshot: launches per step are about one per device op (see the table); it is the nested ATen calls that are in the hundreds |
| the gap closes at batch 8 | held in direction, not in size: at equal output length the graph's advantage is smaller at batch 8 for both models, but nowhere near closed |
| (outcome table) outputs identical | held in every row |

**What the data does not explain.** After the graph, the step is still many times slower than the bandwidth
floor (the `graph/floor` column) and the GPU is still idle for a large share of the step even though there are only a
couple of host launches. So removing launch overhead was necessary and is not sufficient. The profile points at two
places to look next, neither tested yet:

* in all three variants the largest single entry in the top-kernel list is the attention kernel, and in the eager
  static variant it is clearly larger than in the dynamic one, because it attends over the whole padded buffer with a
  mask. That is the part of H2 that survives: attention over padding costs real device time (in the graph variant
  it is the largest entry again, but smaller than in the eager static run, so the effect is not simply "buffer size").
* the other top entries are small matrix-vector kernels and layer-norm kernels that take about ten microseconds
  per call or less. With on the order of a hundred such kernels per step, gaps between them and under-filled SMs are a
  plausible contributor to the remaining idle time; this was not measured. Fewer, fused kernels (or a model large enough
  to give each kernel real work) would be the lever, not more graph tricks.

**Related T4 facts from the same run (not part of the hypotheses above).** The KV cache still does not beat
recomputation at batch 1 on this GPU (it does at batch 8), which is what the investigation started from. Mixed-precision
training: with fp16 autocast chosen automatically (the T4 has no native bf16) the same 1000-step run is several times
faster than the emulated-bf16 run it replaces, at the same validation loss; the numbers are in the "Full training
run" table. The custom RMSNorm kernel is faster than eager in isolation, but whole training steps with it are *slower*
than with LayerNorm in fp16. The forward kernel is fp32-only, and the fwd+bwd microbenchmark in the normalisation
table shows nearly all of the kernel's time is in the backward, which is still reference math and not a kernel.
Writing the backward kernel (and an fp16 path) is the next kernel task; I have not measured how much of the
whole-step slowdown each of the two explains.

## 6. Limits to keep in mind

* A T4 on Colab sits behind 2 slow vCPUs. Host-bound behaviour depends on the host: a fast server
  CPU launches kernels faster, so the *size* of any win measured on Colab is specific to that machine.
  The roofline comparison does not depend on it.
* Roofline peaks are datasheet values, not measured on the device. Only GPUs whose datasheet figures
  were checked are listed in `src/roofline.py`.
* The static decoder is greedy only (graph-safe sampling needs a graph-aware RNG), needs one decoder
  per batch size, and its buffer must hold the whole request. A serving system would round request
  lengths up to a few buckets and keep one graph per bucket.
* Attention over the padded buffer reads the whole buffer each step. For long buffers and large batches
  that extra traffic can outweigh the launch savings; the suite measures this, it does not assume it.
