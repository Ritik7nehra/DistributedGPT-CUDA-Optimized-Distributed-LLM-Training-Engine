// RMSNorm forward kernels (fp32, contiguous, row-major `rows x dim`):
//   y[r, i] = x[r, i] * rsqrt(mean_i(x[r, i]^2) + eps) * w[i]
// Two versions so the benchmark can show what the memory-access pattern is worth:
//   naive      one thread per row, every thread walks its whole row twice (no coalescing);
//   optimized  one block per row, threads stride across the row (coalesced loads) and reduce
//              the sum of squares in shared memory.
#include <cuda_runtime.h>

__global__ void rmsnorm_naive_kernel(const float* x, const float* w, float* out,
                                     int rows, int dim, float eps) {
  int row = blockIdx.x * blockDim.x + threadIdx.x;
  if (row >= rows) return;
  const float* xr = x + (size_t)row * dim;
  float* orow = out + (size_t)row * dim;

  float sum_sq = 0.f;
  for (int i = 0; i < dim; i++) {
    float v = xr[i];
    sum_sq += v * v;
  }
  float inv_rms = rsqrtf(sum_sq / dim + eps);
  for (int i = 0; i < dim; i++) orow[i] = xr[i] * inv_rms * w[i];
}

// T = threads per block, a power of two (the tree reduction below assumes it).
template <int T>
__global__ void rmsnorm_optimized_kernel(const float* x, const float* w, float* out,
                                         int dim, float eps) {
  extern __shared__ float sm[];  // T floats: one partial sum per thread
  int row = blockIdx.x, tid = threadIdx.x;
  const float* xr = x + (size_t)row * dim;
  float* orow = out + (size_t)row * dim;

  float partial = 0.f;
  for (int i = tid; i < dim; i += T) {
    float v = xr[i];
    partial += v * v;
  }
  sm[tid] = partial;
  __syncthreads();

  for (int stride = T / 2; stride > 0; stride >>= 1) {
    if (tid < stride) sm[tid] += sm[tid + stride];
    __syncthreads();
  }
  if (tid == 0) sm[0] = rsqrtf(sm[0] / dim + eps);
  __syncthreads();

  float inv_rms = sm[0];
  for (int i = tid; i < dim; i += T) orow[i] = xr[i] * inv_rms * w[i];
}

void rmsnorm_naive_launch(const float* x, const float* w, float* out, int rows, int dim,
                          float eps, cudaStream_t stream) {
  const int block = 256;
  rmsnorm_naive_kernel<<<(rows + block - 1) / block, block, 0, stream>>>(x, w, out, rows, dim, eps);
}

void rmsnorm_optimized_launch(const float* x, const float* w, float* out, int rows, int dim,
                              float eps, cudaStream_t stream) {
  const int block = 256;
  rmsnorm_optimized_kernel<block><<<rows, block, block * sizeof(float), stream>>>(x, w, out, dim, eps);
}
