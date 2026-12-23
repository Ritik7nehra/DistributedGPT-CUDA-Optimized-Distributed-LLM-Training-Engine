"""Analytical per-step time and per-rank memory of DDP and FSDP training.

Inputs are the model configuration, the world size, a *measured* single-process compute time and
fitted collective costs (``commmodel.AlphaBeta``). Nothing here is tuned to match an outcome:
the two bounds below come from the structure of each strategy, and the benchmark reports where
the measured step falls relative to them.

Time
  DDP   one gradient all-reduce, issued in buckets while backward still runs.
          upper = compute + comm                     (no overlap at all)
          lower = compute + max(0, comm - overlap * compute)   (comm hides behind backward)
  FSDP  per transformer block: all-gather weights (forward), all-gather again (backward, because
        the block was re-sharded after forward), reduce-scatter gradients; the root unit (embeddings,
        final norm, head) is gathered once and not re-sharded before backward.
          upper = compute + comm
          lower = max(compute, comm)                 (prefetching hides every collective)

Memory per rank, fp32 weights, AdamW (two fp32 moments)
  persistent = params + grads + optimizer state = 16 bytes / parameter, divided by the world size
  under FSDP. FSDP2 shards each tensor along dim 0, so a tensor whose first dimension does not
  divide evenly is padded; ``fsdp_persistent_bytes`` accounts for that tensor by tensor and the
  naive ``16 P / world`` figure is kept for comparison.
  peak = persistent + activations (+ the transiently unsharded blocks under FSDP). Activation
  size follows Korthikanti et al. 2022 (``34 s b h`` bytes per layer in 16-bit, doubled for fp32;
  the ``5 a s^2 b`` attention-score term disappears with fused attention).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from .commmodel import AlphaBeta
from model import GPT, GPTConfig

BYTES = 4  # fp32
BUCKET_BYTES = 25 * 2**20  # torch DDP default bucket size (bucket_cap_mb=25)
ADAM_STATE_BYTES_PER_PARAM = 2 * BYTES  # exp_avg + exp_avg_sq


@dataclass(frozen=True)
class ModelShape:
    """Parameter bookkeeping taken from the real module on the meta device."""
    total: int
    per_block: int
    n_layer: int
    root: int  # everything outside the transformer blocks (embeddings, final norm, head)
    shapes: tuple  # every parameter's shape, in module order

    @property
    def total_bytes(self) -> int:
        return self.total * BYTES


def model_shape(cfg: GPTConfig) -> ModelShape:
    with torch.device("meta"):
        m = GPT(cfg)
    per_block = sum(p.numel() for p in m.blocks[0].parameters())
    total = sum(p.numel() for p in m.parameters())
    return ModelShape(total, per_block, cfg.n_layer, total - per_block * cfg.n_layer,
                      tuple(tuple(p.shape) for p in m.parameters()))


# ----------------------------------------------------------------------------- time
def ddp_comm_time(shape: ModelShape, allreduce: AlphaBeta, bucket_bytes: int = BUCKET_BYTES) -> float:
    """All-reduce of every gradient, in buckets of at most ``bucket_bytes``."""
    grad_bytes = shape.total_bytes
    full, rest = divmod(grad_bytes, bucket_bytes)
    return full * allreduce.time(bucket_bytes) + (allreduce.time(rest) if rest else 0.0)


def fsdp_comm_time(shape: ModelShape, allgather: AlphaBeta, reducescatter: AlphaBeta) -> float:
    block_bytes, root_bytes = shape.per_block * BYTES, shape.root * BYTES
    per_block = 2 * allgather.time(block_bytes) + reducescatter.time(block_bytes)
    root = allgather.time(root_bytes) + reducescatter.time(root_bytes)
    return shape.n_layer * per_block + root


def fsdp_collective_count(shape: ModelShape) -> int:
    return 3 * shape.n_layer + 2


def predict_ddp_step(t_compute: float, comm: float, overlap: float = 2 / 3) -> dict:
    """``overlap`` = fraction of compute during which gradients can already be reduced (backward ~ 2/3)."""
    return {"lower": t_compute + max(0.0, comm - overlap * t_compute), "upper": t_compute + comm, "comm": comm}


def predict_fsdp_step(t_compute: float, comm: float) -> dict:
    return {"lower": max(t_compute, comm), "upper": t_compute + comm, "comm": comm}


def judge(measured: float, pred: dict) -> dict:
    """Where the measurement falls against the two bounds, and the error against the nearer one."""
    lo, hi = pred["lower"], pred["upper"]
    if lo <= measured <= hi:
        where, err = "inside", 0.0
    elif measured < lo:
        where, err = "below lower bound", (lo - measured) / measured
    else:
        where, err = "above upper bound", (measured - hi) / measured
    mid = (lo + hi) / 2
    return {"where": where, "error_vs_bounds": err, "error_vs_midpoint": (mid - measured) / measured}


# ----------------------------------------------------------------------------- memory
def persistent_bytes(params: int) -> int:
    """Weights + gradients + AdamW state for ``params`` fp32 parameters."""
    return params * (BYTES + BYTES + ADAM_STATE_BYTES_PER_PARAM)


def ddp_persistent_bytes(shape: ModelShape) -> int:
    return persistent_bytes(shape.total)


def fsdp_persistent_bytes(shape: ModelShape, world: int, rank: int = 0, padded: bool = True) -> int:
    """Per-rank persistent state under FSDP2 (dim-0 sharding). ``padded=False`` is the naive ``16 P / world``."""
    if not padded:
        return persistent_bytes(shape.total) // world
    params = 0
    for s in shape.shapes:
        rest = math.prod(s[1:]) if len(s) > 1 else 1
        chunk = math.ceil(s[0] / world)
        start = min(rank * chunk, s[0])
        stop = min(start + chunk, s[0])
        params += (stop - start) * rest  # torch.chunk semantics: later ranks may hold less (or nothing)
    return persistent_bytes(params)


def activation_bytes(cfg: GPTConfig, batch: int, checkpointed: bool = False, fused_attention: bool = True) -> int:
    """Activations kept for backward (fp32). With activation checkpointing only block inputs are kept."""
    s, b, h, a, L = cfg.block_size, batch, cfg.n_embd, cfg.n_head, cfg.n_layer
    if checkpointed:
        per_layer = s * b * h * BYTES  # the block input
        return L * per_layer + 34 * s * b * h * 2  # + one block's worth while it is recomputed
    per_layer = 34 * s * b * h * 2  # Korthikanti et al., bytes in 16-bit x2 for fp32
    if not fused_attention:
        per_layer += 5 * a * s * s * b * 2
    return L * per_layer + s * b * cfg.vocab_size * BYTES * 2  # logits and their gradient


def ddp_peak_bytes(cfg: GPTConfig, shape: ModelShape, batch: int) -> int:
    return ddp_persistent_bytes(shape) + shape.total_bytes + activation_bytes(cfg, batch)  # + DDP bucket copy


def fsdp_peak_bytes(cfg: GPTConfig, shape: ModelShape, world: int, batch: int, checkpointed: bool = False) -> int:
    transient = 2 * shape.per_block * BYTES + shape.root * BYTES  # the running and the prefetched block, plus the root
    return fsdp_persistent_bytes(shape, world) + transient + activation_bytes(cfg, batch, checkpointed)
