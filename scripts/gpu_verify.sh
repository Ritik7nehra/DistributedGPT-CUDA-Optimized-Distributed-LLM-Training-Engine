#!/usr/bin/env bash
# One command that turns "needs a GPU" into recorded evidence.
#
#   bash scripts/gpu_verify.sh            # on any machine with an NVIDIA GPU + CUDA toolkit
#   LABEL=t4x2 SKIP_INSTALL=1 bash scripts/gpu_verify.sh
#
# It runs, in order, and records everything under benchmarks/results/ and runs/<label>/:
#   1. the full pytest suite, including the GPU-only CUDA-kernel tests
#   2. DDP / FSDP2 equivalence against a single process over NCCL (needs >= 2 GPUs)
#   3. every benchmark suite: custom CUDA kernels, attention, norm, decode (dynamic cache vs static
#      cache vs CUDA graph), train+MFU, DDP scaling over NCCL, peak memory of DDP vs FSDP vs
#      FSDP+activation checkpointing - plus a profiler pass over one decode step (launches/step, GPU idle)
#   4. the multi-seed training study, and the serving benchmark (continuous batching, paged KV cache)
#   5. real torchrun DDP and FSDP training runs (when >= 2 GPUs)
# and finishes by regenerating benchmarks/RESULTS.md and bundling a gpu_evidence_<label>.tgz.
# A failing step does not stop the others - the failure itself is evidence - but the script
# exits non-zero at the end if anything failed.

set -uo pipefail
cd "$(dirname "$0")/.."

if ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "nvidia-smi not found: this script needs an NVIDIA GPU and driver." >&2
  exit 2
fi
command -v nvcc >/dev/null 2>&1 || echo "WARNING: nvcc not found - the custom CUDA kernels cannot be built; the kernels suite will record that error."

NGPU=$(nvidia-smi -L | wc -l | tr -d ' ')
GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
LABEL=${LABEL:-$(echo "${GPU_NAME}" | tr ' ' '-' | tr '[:upper:]' '[:lower:]')-x${NGPU}}
PY=${PYTHON:-python3}
OUT=runs/${LABEL}
mkdir -p "${OUT}"
FAILED=()

echo "== ${GPU_NAME} x${NGPU}  (label: ${LABEL})"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv

if [ -z "${SKIP_INSTALL:-}" ]; then
  ${PY} -m pip install -q -r requirements.txt || FAILED+=("pip install")
fi
${PY} - <<'EOF' || { echo "PyTorch cannot see a CUDA device" >&2; exit 2; }
import torch, sys
assert torch.cuda.is_available(), "torch.cuda.is_available() is False"
print("torch", torch.__version__, "| cuda", torch.version.cuda, "| devices", torch.cuda.device_count())
EOF

step() { # step <name> <command...>
  local name=$1; shift
  echo; echo "---- ${name}"
  if ! "$@"; then FAILED+=("${name}"); echo "!! ${name} FAILED"; fi
}

[ -f data/input.txt ] || ${PY} scripts/prepare_data.py     # offline corpus; or set up data/input.txt yourself
step "verify_all (pytest + NCCL equivalence)" ${PY} scripts/verify_all.py --label "${LABEL}"
step "benchmarks"                             ${PY} benchmarks/run_all.py --label "${LABEL}"
step "decode profile (small, batch 1)"      ${PY} scripts/profile_decode.py --size small --batch 1 --new 64 --label "${LABEL}"
step "serving benchmark (continuous batching, paged KV)" ${PY} benchmarks/serving_bench.py --label "${LABEL}"
if [ "${NGPU}" -ge 2 ]; then
  step "distributed performance model (NCCL)" ${PY} benchmarks/perfmodel_bench.py --label "${LABEL}"
  step "fault tolerance (NCCL)"               ${PY} benchmarks/ft_bench.py --label "${LABEL}"
fi
step "training study"                         ${PY} scripts/run_study.py --steps 1500 --label "${LABEL}"
step "single-GPU training (gpt_small, MFU)"   ${PY} src/train.py --data data/input.txt --config configs/gpt_small.yaml \
                                                --max-steps 1000 --out-dir "${OUT}/single"

if [ "${NGPU}" -ge 2 ]; then
  step "torchrun DDP x${NGPU}"  torchrun --standalone --nproc_per_node="${NGPU}" dgpt_dist/ddp_train.py \
                                  --data data/input.txt --config configs/distributed.yaml --max-steps 300 --out-dir "${OUT}/ddp"
  step "torchrun FSDP x${NGPU} (+activation checkpointing)" torchrun --standalone --nproc_per_node="${NGPU}" \
                                  dgpt_dist/fsdp_train.py --data data/input.txt --config configs/distributed.yaml \
                                  --max-steps 300 --activation-checkpointing --out-dir "${OUT}/fsdp"
else
  echo "Only 1 GPU: skipping torchrun DDP/FSDP runs (needs >= 2)."
fi

# the report reads benchmarks/results/train-<label>*.json; copy each run's summary there so the bundle is current
for kind in single ddp fsdp; do
  if [ -f "${OUT}/${kind}/summary.json" ]; then
    if [ "${kind}" = "single" ]; then dest="benchmarks/results/train-${LABEL}.json"; else dest="benchmarks/results/train-${LABEL}-${kind}.json"; fi
    cp "${OUT}/${kind}/summary.json" "${dest}"
  fi
done
${PY} benchmarks/report.py
tar czf "gpu_evidence_${LABEL}.tgz" benchmarks/results benchmarks/RESULTS.md "${OUT}"/*/summary.json "${OUT}"/*/logs 2>/dev/null
echo; echo "Evidence bundle: gpu_evidence_${LABEL}.tgz"
if [ ${#FAILED[@]} -gt 0 ]; then
  echo "FAILED STEPS: ${FAILED[*]}" >&2
  exit 1
fi
echo "All steps passed."
