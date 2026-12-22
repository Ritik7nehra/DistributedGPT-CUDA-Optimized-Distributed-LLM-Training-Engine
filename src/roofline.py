"""Analytical roofline model for one autoregressive decode step.

A decode step does very little arithmetic per byte it moves (every weight is read once to
produce one token per sequence), so on a GPU its time should be bounded below by

    floor = max( bytes_moved / memory_bandwidth ,  flops / peak_flops )

This module computes that floor from the model configuration alone. Comparing it with a
*measured* step time says how much of the measured time the hardware could possibly explain:
a step that takes 3 ms where the floor is 0.15 ms is not limited by the GPU, it is limited by
something in front of it (Python dispatch, kernel launches, synchronisation).

Peak numbers are published datasheet values, not measurements. A GPU is only listed once its
datasheet figures have been checked; for any other device pass ``Spec`` explicitly.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from model import GPT, GPTConfig


@dataclass(frozen=True)
class Spec:
    name: str
    bandwidth_gbps: float  # DRAM bandwidth, GB/s
    tflops_fp32: float  # CUDA-core fp32
    tflops_fp16: float  # tensor-core fp16 with fp32 accumulate (dense)


# NVIDIA Tesla T4 datasheet: 320 GB/s GDDR6, 8.1 TFLOPS fp32, 65 TFLOPS fp16 tensor cores.
SPECS = {"T4": Spec("Tesla T4", 320.0, 8.1, 65.0)}


def find_spec(gpu_name: str | None) -> Spec | None:
    return next((s for key, s in SPECS.items() if gpu_name and key in gpu_name), None)


@dataclass(frozen=True)
class StepCost:
    weight_bytes: float  # parameters read once per step
    kv_read_bytes: float  # cached keys + values read by attention
    kv_write_bytes: float  # the new token's key + value
    flops: float

    @property
    def bytes(self) -> float:
        return self.weight_bytes + self.kv_read_bytes + self.kv_write_bytes

    @property
    def intensity(self) -> float:
        """FLOPs per byte moved."""
        return self.flops / self.bytes


def param_counts(cfg: GPTConfig) -> dict[str, int]:
    """Exact parameter counts, taken from the real module on the meta device (no memory)."""
    with torch.device("meta"):
        m = GPT(cfg)
    return {
        "blocks": sum(p.numel() for p in m.blocks.parameters()),
        "ln_f": sum(p.numel() for p in m.ln_f.parameters()),
        "head": m.head.weight.numel(),
        "tok_emb": m.tok_emb.weight.numel(),
        "pos_emb": m.pos_emb.weight.numel(),
    }


def decode_step_cost(cfg: GPTConfig, batch: int, ctx: int, dtype_bytes: int = 4) -> StepCost:
    """Cost of generating one token for each of ``batch`` sequences with ``ctx`` cached tokens.

    Ignored on purpose: activations (a few KB per layer at batch 1) and the embedding table,
    of which only ``batch`` rows are read. Both are far below the weight traffic.
    """
    n = param_counts(cfg)
    c, layers = cfg.n_embd, cfg.n_layer
    weights = (n["blocks"] + n["ln_f"] + n["head"]) * dtype_bytes + 2 * batch * c * dtype_bytes
    kv_read = 2 * layers * batch * ctx * c * dtype_bytes
    kv_write = 2 * layers * batch * c * dtype_bytes
    matmul_params = n["blocks"] + n["head"]  # biases/norm weights are noise next to the matrices
    flops = 2.0 * batch * matmul_params + 4.0 * layers * batch * ctx * c  # QK^T and PV
    return StepCost(float(weights), float(kv_read), float(kv_write), flops)


def step_floor(cost: StepCost, spec: Spec, precision: str = "fp32") -> dict:
    """Lower bound on one step's time on ``spec`` and which resource sets it."""
    tflops = spec.tflops_fp16 if precision == "fp16" else spec.tflops_fp32
    mem_ms = cost.bytes / (spec.bandwidth_gbps * 1e9) * 1e3
    flop_ms = cost.flops / (tflops * 1e12) * 1e3
    return {
        "mem_ms": mem_ms,
        "flop_ms": flop_ms,
        "floor_ms": max(mem_ms, flop_ms),
        "bound": "memory" if mem_ms >= flop_ms else "compute",
        "intensity": cost.intensity,
        "ridge": tflops * 1e12 / (spec.bandwidth_gbps * 1e9),  # FLOPs/byte where the two limits meet
    }
