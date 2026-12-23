// PyTorch bindings for the CUDA kernels in ../vector_add.cu and ../rmsnorm.cu.
//
// Every entry point validates its inputs, makes the tensor's device current (so a tensor on cuda:1 is
// processed by cuda:1 even while cuda:0 is current), launches on PyTorch's *current* stream (so the
// kernel is ordered after the work that produced its inputs, also on side streams and while a CUDA
// graph is being captured) and checks the launch for errors.
#include <climits>

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>

void vector_add_launch(const float*, const float*, float*, int, cudaStream_t);
void rmsnorm_naive_launch(const float*, const float*, float*, int, int, float, cudaStream_t);
void rmsnorm_optimized_launch(const float*, const float*, float*, int, int, float, cudaStream_t);

static void check_input(const torch::Tensor& t, const char* name) {
  TORCH_CHECK(t.is_cuda(), name, " must be a CUDA tensor");
  TORCH_CHECK(t.scalar_type() == torch::kFloat32, name, " must be float32");
  TORCH_CHECK(t.is_contiguous(), name, " must be contiguous");
}

torch::Tensor vector_add(torch::Tensor a, torch::Tensor b) {
  check_input(a, "a");
  check_input(b, "b");
  TORCH_CHECK(a.sizes() == b.sizes(), "a and b must have the same shape");
  TORCH_CHECK(a.device() == b.device(), "a and b must be on the same device");
  TORCH_CHECK(a.numel() <= INT_MAX, "vector_add indexes with int32: at most 2^31-1 elements");

  const c10::cuda::CUDAGuard device_guard(a.device());
  auto c = torch::empty_like(a);
  if (a.numel() == 0) return c;  // a launch with zero blocks is an invalid configuration
  vector_add_launch(a.data_ptr<float>(), b.data_ptr<float>(), c.data_ptr<float>(),
                    static_cast<int>(a.numel()), at::cuda::getCurrentCUDAStream());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return c;
}

torch::Tensor rmsnorm(torch::Tensor x, torch::Tensor w, double eps, bool optimized) {
  check_input(x, "x");
  check_input(w, "weight");
  TORCH_CHECK(x.dim() == 2 && w.dim() == 1 && w.size(0) == x.size(1),
              "x must be (rows, dim) and weight (dim,)");
  TORCH_CHECK(x.device() == w.device(), "x and weight must be on the same device");
  TORCH_CHECK(x.size(0) <= INT_MAX && x.size(1) <= INT_MAX, "rmsnorm indexes with int32");

  const c10::cuda::CUDAGuard device_guard(x.device());
  auto out = torch::empty_like(x);
  if (x.numel() == 0) return out;
  const int rows = static_cast<int>(x.size(0));
  const int dim = static_cast<int>(x.size(1));
  auto stream = at::cuda::getCurrentCUDAStream();
  if (optimized) {
    rmsnorm_optimized_launch(x.data_ptr<float>(), w.data_ptr<float>(), out.data_ptr<float>(),
                             rows, dim, static_cast<float>(eps), stream);
  } else {
    rmsnorm_naive_launch(x.data_ptr<float>(), w.data_ptr<float>(), out.data_ptr<float>(),
                         rows, dim, static_cast<float>(eps), stream);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("vector_add", &vector_add);
  m.def("rmsnorm", &rmsnorm, py::arg("x"), py::arg("weight"), py::arg("eps") = 1e-6,
        py::arg("optimized") = true);
}
