import pytest
import torch

from dgpt_kernels import ops


def test_rmsnorm_fallback_matches_definition():
    torch.manual_seed(0)
    x, w, eps = torch.randn(8, 32), torch.rand(32) + 0.5, 1e-6
    expected = torch.empty_like(x)
    for r in range(x.shape[0]):
        row = x[r]
        expected[r] = row / torch.sqrt((row * row).mean() + eps) * w
    assert torch.allclose(ops.rmsnorm(x, w, eps=eps), expected, atol=1e-5)


def test_rmsnorm_handles_nd_input_and_low_precision():
    x, w = torch.randn(2, 3, 16), torch.ones(16)
    assert ops.rmsnorm(x, w).shape == x.shape
    assert ops.rmsnorm(x.bfloat16(), w.bfloat16()).dtype == torch.bfloat16


def test_vector_add_fallback():
    a, b = torch.randn(1000), torch.randn(1000)
    assert torch.allclose(ops.vector_add(a, b), a + b)


def test_kernels_unavailable_without_cuda():
    if torch.cuda.is_available():
        pytest.skip("CUDA present")
    assert ops.kernels_available() is False
    assert ops.load_error() is not None


def test_analytic_backward_matches_autograd():
    """The hand-written RMSNorm gradient (used behind the CUDA kernel) is exact."""
    torch.manual_seed(0)
    x = torch.randn(6, 24, dtype=torch.float64, requires_grad=True)
    w = (torch.rand(24, dtype=torch.float64) + 0.5).requires_grad_()
    g = torch.randn(6, 24, dtype=torch.float64)
    ops.rmsnorm_reference(x, w, 1e-6).backward(g)
    dx, dw = ops.rmsnorm_backward_reference(g, x.detach(), w.detach(), 1e-6)
    assert torch.allclose(dx, x.grad, atol=1e-10) and torch.allclose(dw, w.grad, atol=1e-10)


def test_autograd_function_gradcheck(monkeypatch):
    """Run the *real* autograd.Function (forward swapped for the reference) through gradcheck."""
    monkeypatch.setattr(
        ops._RMSNormFunction,
        "_forward_impl",
        # dtype-preserving forward: the reference upcasts to fp32, which would add noise that
        # gradcheck's float64 finite differences are sensitive to
        staticmethod(lambda x, w, eps, optimized: x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * w),
    )
    torch.manual_seed(1)
    x = torch.randn(5, 12, dtype=torch.float64, requires_grad=True)
    w = (torch.rand(12, dtype=torch.float64) + 0.5).requires_grad_()
    assert torch.autograd.gradcheck(lambda a, b: ops._RMSNormFunction.apply(a, b, 1e-6, True), (x, w))


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires NVIDIA GPU")
@pytest.mark.parametrize("rows,dim", [(1, 64), (64, 256), (4096, 1024), (33, 1000)])
@pytest.mark.parametrize("optimized", [False, True])
def test_cuda_rmsnorm_matches_reference_and_gradients(rows, dim, optimized):
    assert ops.kernels_available(), ops.load_error()
    torch.manual_seed(0)
    x = torch.randn(rows, dim, device="cuda", requires_grad=True)
    w = (torch.rand(dim, device="cuda") + 0.5).requires_grad_()
    out = ops.rmsnorm(x, w, optimized=optimized)
    ref = ops.rmsnorm_reference(x, w)
    assert torch.allclose(out, ref, atol=1e-4, rtol=1e-4)
    g = torch.randn_like(out)
    gx, gw = torch.autograd.grad(out, (x, w), g)
    rx, rw = torch.autograd.grad(ref, (x, w), g)
    assert torch.allclose(gx, rx, atol=1e-3, rtol=1e-3) and torch.allclose(gw, rw, atol=1e-2, rtol=1e-3)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires NVIDIA GPU")
def test_cuda_vector_add():
    assert ops.kernels_available(), ops.load_error()
    a, b = torch.randn(1 << 20, device="cuda"), torch.randn(1 << 20, device="cuda")
    assert torch.equal(ops.vector_add(a, b), a + b)
