"""Custom CUDA ops with a differentiable, pure-PyTorch fallback.

The CUDA extension (``dgpt_kernels/*.cu``) is built lazily on first use. Everything here
degrades to plain PyTorch when CUDA, the toolchain or the dtype is unsupported, so the
rest of the code base never has to special-case the device.

Autograd: the CUDA kernels only implement the *forward* pass. ``rmsnorm`` therefore wraps
them in an ``autograd.Function`` whose backward is the analytic RMSNorm gradient written in
PyTorch. That backward is verified against autograd of the reference implementation with
``torch.autograd.gradcheck`` in ``tests/test_cuda_kernels.py`` (runs on CPU).
"""

from __future__ import annotations

import warnings

import torch

_kernels = None
_load_error: Exception | None = None


def _try_load() -> None:
    global _kernels, _load_error
    if _kernels is not None or _load_error is not None:
        return
    if not torch.cuda.is_available():
        _load_error = RuntimeError("no CUDA device available")
        return
    try:
        from dgpt_kernels.bindings.build import load_kernels

        _kernels = load_kernels(verbose=False)
    except Exception as exc:  # compiler/toolchain problems must never crash training
        _load_error = exc


def kernels_available() -> bool:
    _try_load()
    return _kernels is not None


def load_error() -> Exception | None:
    _try_load()
    return _load_error


def warn_if_unavailable() -> None:
    _try_load()
    if _kernels is None:
        warnings.warn(
            f"Custom CUDA kernels unavailable ({_load_error}); using PyTorch fallback.",
            stacklevel=2,
        )


# --------------------------------------------------------------------------- reference math
def rmsnorm_reference(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """RMSNorm computed in fp32 (LLaMA convention) and cast back to the input dtype."""
    xf = x.float()
    out = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (out * weight.float()).to(x.dtype)


def rmsnorm_backward_reference(
    grad_out: torch.Tensor, x: torch.Tensor, weight: torch.Tensor, eps: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """Analytic gradients of y = x * r * w with r = rsqrt(mean(x^2) + eps).

    dL/dx = r * (g*w) - x * r^3 * mean((g*w) * x)
    dL/dw = sum over rows of g * x * r
    """
    d = x.shape[-1]
    r = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps)
    gw = grad_out * weight
    dx = r * gw - x * (r**3) * (gw * x).sum(dim=-1, keepdim=True) / d
    dw = (grad_out * x * r).reshape(-1, d).sum(dim=0)
    return dx, dw


# --------------------------------------------------------------------------- autograd glue
def _cuda_rmsnorm_forward(x2d: torch.Tensor, weight: torch.Tensor, eps: float, optimized: bool):
    return _kernels.rmsnorm(x2d, weight, eps, optimized)


class _RMSNormFunction(torch.autograd.Function):
    """CUDA forward (via ``_forward_impl``) + analytic PyTorch backward."""

    _forward_impl = staticmethod(_cuda_rmsnorm_forward)  # swapped for the reference in tests

    @staticmethod
    def forward(ctx, x2d, weight, eps, optimized):
        ctx.save_for_backward(x2d, weight)
        ctx.eps = eps
        return _RMSNormFunction._forward_impl(x2d, weight, eps, optimized)

    @staticmethod
    def backward(ctx, grad_out):
        x2d, weight = ctx.saved_tensors
        dx, dw = rmsnorm_backward_reference(grad_out.contiguous(), x2d, weight, ctx.eps)
        return dx, dw, None, None


def _can_use_kernel(x: torch.Tensor, weight: torch.Tensor) -> bool:
    return (
        _kernels is not None
        and x.is_cuda
        and x.dtype == torch.float32
        and weight.dtype == torch.float32
    )


# --------------------------------------------------------------------------- public ops
def vector_add(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    _try_load()
    if _kernels is not None and a.is_cuda and a.dtype == torch.float32 and b.dtype == torch.float32:
        return _kernels.vector_add(a.contiguous(), b.contiguous())
    return a + b


def rmsnorm(
    x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6, optimized: bool = True
) -> torch.Tensor:
    """RMSNorm over the last dim. Uses the CUDA kernel for fp32 CUDA tensors, else PyTorch."""
    _try_load()
    if not _can_use_kernel(x, weight):
        return rmsnorm_reference(x, weight, eps)
    shape = x.shape
    x2d = x.reshape(-1, shape[-1]).contiguous()
    out = _RMSNormFunction.apply(x2d, weight.contiguous(), eps, optimized)
    return out.view(shape)
