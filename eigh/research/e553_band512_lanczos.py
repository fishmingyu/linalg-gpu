"""Full-basis band Lanczos feasibility screen for mixed512 native B16 rows."""

from __future__ import annotations

import functools
import statistics

import torch

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


NAME = "e553_band512_full_lanczos_b16"
SOURCE = r'''
#include <cuda_runtime.h>

static __device__ __forceinline__ float warp_sum(float value) {
  value += __shfl_down_sync(0xffffffffu, value, 16);
  value += __shfl_down_sync(0xffffffffu, value, 8);
  value += __shfl_down_sync(0xffffffffu, value, 4);
  value += __shfl_down_sync(0xffffffffu, value, 2);
  value += __shfl_down_sync(0xffffffffu, value, 1);
  return value;
}

static __device__ __forceinline__ float block_sum(
    float value, float* partial, float* scalar) {
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  value = warp_sum(value);
  if (lane == 0) partial[warp] = value;
  __syncthreads();
  if (warp == 0) {
    value = lane < 16 ? partial[lane] : 0.0f;
    value = warp_sum(value);
    if (lane == 0) scalar[0] = value;
  }
  __syncthreads();
  return scalar[0];
}

extern "C" __global__ __launch_bounds__(512, 1)
void e553_band512_full_lanczos_b16(
    const float* __restrict__ matrix,
    float* __restrict__ basis,
    float* __restrict__ tridiagonal) {
  constexpr int N = 512;
  constexpr int B = 16;
  const int row = threadIdx.x;
  const int batch = blockIdx.x;
  const long long base = (long long)batch * N * N;
  __shared__ float q_shared[N];
  __shared__ float partial[16];
  __shared__ float scalar[1];

  unsigned hash = (unsigned)(row + 1) * 747796405u + 2891336453u;
  hash ^= hash >> 16;
  float q_previous = 0.0f;
  float q_current = (hash & 1u ? 1.0f : -1.0f) * 0.04419417382415922f;
  float beta_previous = 0.0f;
  q_shared[row] = q_current;
  __syncthreads();

  #pragma unroll 1
  for (int step = 0; step < N; ++step) {
    basis[base + (long long)row * N + step] = q_current;
    float work = -beta_previous * q_previous;
    const int begin = max(0, row - B);
    const int end = min(N - 1, row + B);
    #pragma unroll 1
    for (int column = begin; column <= end; ++column)
      work = fmaf(matrix[base + (long long)row * N + column],
                  q_shared[column], work);
    const float alpha = block_sum(q_current * work, partial, scalar);
    work -= alpha * q_current;
    const float norm2 = block_sum(work * work, partial, scalar);
    const float beta = sqrtf(fmaxf(norm2, 1.0e-30f));
    if (row == step) {
      tridiagonal[base + (long long)step * N + step] = alpha;
      if (step + 1 < N) {
        tridiagonal[base + (long long)step * N + step + 1] = beta;
        tridiagonal[base + (long long)(step + 1) * N + step] = beta;
      }
    }
    q_previous = q_current;
    q_current = work / beta;
    beta_previous = beta;
    q_shared[row] = q_current;
    __syncthreads();
  }
}
'''


@functools.cache
def kernel():
    return sub.CUDAKernel(sub._fast_nvrtc_compile(SOURCE, NAME), NAME)


@torch.no_grad()
def reduce(matrix: torch.Tensor):
    basis = torch.empty_like(matrix)
    tri = torch.zeros_like(matrix)
    kernel().launch(
        (matrix.shape[0], 1, 1),
        (512, 1, 1),
        (matrix, basis, tri),
    )
    return basis, tri


@torch.no_grad()
def polar(vectors: torch.Tensor, steps: int):
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("high")
    identity = torch.eye(512, device=vectors.device).expand(
        vectors.shape[0], -1, -1
    )
    for _ in range(steps):
        vectors = 0.5 * vectors @ (3.0 * identity - vectors.mT @ vectors)
    torch.set_float32_matmul_precision(previous)
    return vectors


@torch.no_grad()
def solve(matrix: torch.Tensor, polar_steps: int):
    basis, tri = reduce(matrix)
    if polar_steps:
        basis = polar(basis, polar_steps)
    vectors = torch.empty_like(matrix)
    values = torch.empty((matrix.shape[0], 512), device=matrix.device)
    workspace = torch.empty_like(matrix)
    sub._e187_mixed_tridiag24_kernel().launch(
        (matrix.shape[0], 1, 1),
        (512, 1, 1),
        (tri, vectors, values, workspace),
    )
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("high")
    vectors = basis @ vectors
    torch.set_float32_matmul_precision(previous)
    return vectors, values


def timed(function, repeats=7):
    function()
    torch.cuda.synchronize()
    samples = []
    for _ in range(repeats):
        clear_l2_cache()
        begin = torch.cuda.Event(True)
        end = torch.cuda.Event(True)
        begin.record()
        output = function()
        end.record()
        end.synchronize()
        samples.append(begin.elapsed_time(end))
        del output
    return statistics.median(samples), samples


@torch.no_grad()
def main():
    data = generate_input(
        640, 512, 2, benchmark_input_seed(770001), "mixed"
    )
    matrix = data[sub.mixed_profile_masks(data)["band"]].contiguous()
    basis, tri = reduce(matrix)
    identity = torch.eye(512, device=matrix.device)
    orth = (basis.mT @ basis - identity).abs().sum(1).amax()
    print(f"basis_orth_l1={float(orth):.6g}", flush=True)
    for name, function in (
        ("reduce", lambda: reduce(matrix)),
        ("solve_p0", lambda: solve(matrix, 0)),
        ("solve_p1", lambda: solve(matrix, 1)),
        ("solve_p2", lambda: solve(matrix, 2)),
    ):
        median, samples = timed(function)
        output = function() if name != "reduce" else None
        check = None if output is None else check_implementation(matrix, output)
        print(
            f"{name} median={median:.4f} samples={samples} check={check}",
            flush=True,
        )


if __name__ == "__main__":
    main()
