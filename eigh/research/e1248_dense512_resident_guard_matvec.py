"""E1248: resident dense512 guard matvec plus finite scan.

This extends E1247 by keeping column 356 in shared memory and evaluating
``A @ q`` inside the same one-CTA-per-matrix guard.  It removes the N=1
batched GEMM and its product tensor while retaining all guard decisions.
"""

import functools

import torch

import submission as sub
from research import e1247_dense512_fused_final_guard as base


NAME = "e1248_dense512_resident_guard_matvec"
SOURCE = r'''
#include <cuda_runtime.h>

__device__ __forceinline__ float warp_sum(float x) {
  x += __shfl_down_sync(0xffffffffu, x, 16);
  x += __shfl_down_sync(0xffffffffu, x, 8);
  x += __shfl_down_sync(0xffffffffu, x, 4);
  x += __shfl_down_sync(0xffffffffu, x, 2);
  x += __shfl_down_sync(0xffffffffu, x, 1);
  return x;
}

__device__ __forceinline__ float warp_max(float x) {
  x = fmaxf(x, __shfl_down_sync(0xffffffffu, x, 16));
  x = fmaxf(x, __shfl_down_sync(0xffffffffu, x, 8));
  x = fmaxf(x, __shfl_down_sync(0xffffffffu, x, 4));
  x = fmaxf(x, __shfl_down_sync(0xffffffffu, x, 2));
  x = fmaxf(x, __shfl_down_sync(0xffffffffu, x, 1));
  return x;
}

extern "C" __global__ __launch_bounds__(256, 4)
void e1248_dense512_resident_guard_matvec(
    const float* __restrict__ data,
    const float* __restrict__ vectors,
    const float* __restrict__ values,
    const bool* __restrict__ deferred,
    bool* __restrict__ failed,
    int batch) {
  constexpr int N = 512;
  constexpr int COLUMN = 356;
  const int matrix = blockIdx.x;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  if (matrix >= batch) return;
  const long long base = (long long)matrix * N * N;
  const long long lbase = (long long)matrix * N;

  __shared__ float q[512];
  q[tid] = vectors[base + (long long)tid * N + COLUMN];
  q[tid + 256] = vectors[base + (long long)(tid + 256) * N + COLUMN];
  __syncthreads();

  int bad = 0;
  for (int index = tid; index < N * N; index += blockDim.x)
    bad |= !isfinite(vectors[base + index]);
  for (int index = tid; index < N; index += blockDim.x)
    bad |= !isfinite(values[lbase + index]);

  float residual2 = 0.0f;
  for (int row = warp; row < N; row += 8) {
    float dot = 0.0f;
    for (int column = lane; column < N; column += 32)
      dot = fmaf(data[base + (long long)row * N + column], q[column], dot);
    dot = warp_sum(dot);
    if (lane == 0) {
      const float residual = dot - q[row] * values[lbase + COLUMN];
      residual2 = fmaf(residual, residual, residual2);
    }
  }
  float value_scale = 0.0f;
  for (int index = tid; index < N; index += blockDim.x)
    value_scale = fmaxf(value_scale, fabsf(values[lbase + index]));
  residual2 = warp_sum(residual2);
  value_scale = warp_max(value_scale);

  __shared__ float residual_warp[8];
  __shared__ float scale_warp[8];
  __shared__ int bad_warp[8];
  if (lane == 0) {
    residual_warp[warp] = residual2;
    scale_warp[warp] = value_scale;
    bad_warp[warp] = bad;
  }
  __syncthreads();
  if (warp == 0) {
    float residual = lane < 8 ? residual_warp[lane] : 0.0f;
    float scale = lane < 8 ? scale_warp[lane] : 0.0f;
    int nonfinite = lane < 8 ? bad_warp[lane] : 0;
    residual = warp_sum(residual);
    scale = warp_max(scale);
    for (int offset = 16; offset; offset >>= 1)
      nonfinite |= __shfl_down_sync(0xffffffffu, nonfinite, offset);
    if (lane == 0) {
      scale = fmaxf(scale, 1.0e-30f);
      const float score = sqrtf(residual) / scale;
      failed[matrix] = deferred[matrix] || nonfinite || !isfinite(score)
          || score > 6.0e-3f;
    }
  }
}
'''


@functools.lru_cache(maxsize=1)
def kernel():
    return sub.CUDAKernel(sub._fast_nvrtc_compile(SOURCE, NAME), NAME)


@torch.no_grad()
def fused_failed(data, vectors, values):
    batch = vectors.shape[0]
    failed = torch.empty((batch,), device=vectors.device, dtype=torch.bool)
    kernel().launch(
        (batch, 1, 1),
        (256, 1, 1),
        (
            data,
            vectors,
            values,
            sub._E083_DEFERRED_INNER_FAILED,
            failed,
            batch,
        ),
    )
    return failed


@torch.no_grad()
def candidate(data):
    vectors, values = sub._e083_dense512_impl(data, safe_split=False)
    failed = fused_failed(data, vectors, values)
    if not bool(failed.any().item()):
        return vectors, values
    failed_data = data[failed].contiguous()
    safe_vectors, safe_values = sub._e083_dense512_impl(
        failed_data, safe_split=True
    )
    still_failed = fused_failed(failed_data, safe_vectors, safe_values)
    if bool(still_failed.any().item()):
        exact_values, exact_vectors = torch.linalg.eigh(
            failed_data[still_failed].contiguous()
        )
        safe_vectors = safe_vectors.clone()
        safe_values = safe_values.clone()
        safe_vectors[still_failed] = exact_vectors
        safe_values[still_failed] = exact_values
    vectors = vectors.clone()
    values = values.clone()
    vectors[failed] = safe_vectors
    values[failed] = safe_values
    return vectors, values


base.NAME = NAME
base.kernel = kernel
base.candidate = candidate
base.OUTPUT = base.ROOT / "results/e1248_dense512_resident_guard_matvec.json"


if __name__ == "__main__":
    base.main()
