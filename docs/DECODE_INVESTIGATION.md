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

Not yet recorded on a GPU. The static decoder, the roofline model and the profiler are tested on CPU
(`tests/test_static_decode.py`, `tests/test_roofline.py`, `tests/test_profile_decode.py`), but the
CUDA-graph capture and the CUDA side of the profiler have not been run on an NVIDIA device. They
run in the next `scripts/gpu_verify.sh` / Colab pass; the results land in `RESULTS.md` section 5 and
the README CUDA section, and this section should then be rewritten to say which hypothesis the data
supports (and what the rejected ones predicted that did not happen).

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
