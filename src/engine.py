"""The one optimizer step shared by single-GPU, DDP and FSDP training.

Keeping it in one place is what makes the equivalences below testable:

* ``accum`` micro-batches of size B  ==  one batch of size ``accum * B``  (same gradients)
* DDP over W ranks, each fed 1/W of a global batch  ==  one process fed the whole batch
"""

from __future__ import annotations

from contextlib import nullcontext

import torch


def amp_supported(device_type: str, dtype: torch.dtype = torch.bfloat16) -> bool:
    """Mixed precision is a win on CUDA and (measured: 1.8x on an M-series GPU) on MPS.

    On CPU it is far slower than fp32 on most chips (see benchmarks/RESULTS.md), so it stays off.
    bf16 on MPS needs macOS 14+.
    """
    if device_type == "cuda":
        return True
    if device_type == "mps":
        return dtype != torch.bfloat16 or torch.backends.mps.is_macos_or_newer(14, 0)
    return False


def autocast_context(device_type: str, enabled: bool, dtype: torch.dtype = torch.bfloat16):
    if enabled and amp_supported(device_type, dtype):
        return torch.autocast(device_type=device_type, dtype=dtype)
    return nullcontext()


def make_grad_scaler(device_type: str, enabled: bool, dtype: torch.dtype):
    """Loss scaling is only needed for fp16; bf16 has fp32's exponent range."""
    if enabled and device_type == "cuda" and dtype == torch.float16:
        return torch.amp.GradScaler("cuda")
    return None


def train_step(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    micro_batches: list[tuple[torch.Tensor, torch.Tensor]],
    grad_clip: float,
    device: str | torch.device,
    amp: bool = False,
    amp_dtype: torch.dtype = torch.bfloat16,
    scaler=None,
):
    """Forward/backward over ``micro_batches`` then one optimizer step.

    Gradients are averaged over micro-batches (each loss is divided by their count). For
    DDP/FSDP the gradient all-reduce is skipped on all but the last micro-batch via
    ``no_sync()``. Returns ``(mean_loss, grad_norm)`` as device tensors (no host sync).
    """
    device_type = torch.device(device).type
    n = len(micro_batches)
    optimizer.zero_grad(set_to_none=True)
    total = torch.zeros((), device=device)
    for i, (x, y) in enumerate(micro_batches):
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        last = i == n - 1
        sync_ctx = model.no_sync() if (not last and hasattr(model, "no_sync")) else nullcontext()
        with sync_ctx:
            with autocast_context(device_type, amp, amp_dtype):
                _, loss = model(x, y)
            scaled = loss / n
            (scaler.scale(scaled) if scaler is not None else scaled).backward()
        total += loss.detach() / n

    if scaler is not None:
        scaler.unscale_(optimizer)
    if hasattr(model, "clip_grad_norm_"):  # FSDP shards gradients: it needs its own clip
        grad_norm = model.clip_grad_norm_(grad_clip)
    else:
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)

    if scaler is not None:
        scaler.step(optimizer)
        scaler.update()
    else:
        optimizer.step()
    return total, grad_norm


@torch.no_grad()
def evaluate(
    model: torch.nn.Module,
    dataset,
    device: str | torch.device,
    batch_size: int,
    n_batches: int,
    amp: bool = False,
    amp_dtype: torch.dtype = torch.bfloat16,
    rank: int = 0,
    world: int = 1,
) -> float:
    """Mean loss over a *fixed* set of validation windows (comparable across runs).

    With ``world > 1`` the windows are sharded across ranks and the partial sums are
    all-reduced, so every rank returns the same global mean. All ranks must call this.
    """
    was_training = model.training
    model.eval()
    all_idx = dataset.eval_indices(batch_size * n_batches)
    mine = all_idx[rank::world]
    device_type = torch.device(device).type
    total = torch.zeros((), device=device, dtype=torch.float32)
    for chunk in mine.split(batch_size):
        x, y = dataset.batch(chunk)
        with autocast_context(device_type, amp, amp_dtype):
            _, loss = model(x.to(device), y.to(device))
        total += loss.float() * len(chunk)
    if world > 1:
        torch.distributed.all_reduce(total)
    model.train(was_training)
    return (total / len(all_idx)).item()
