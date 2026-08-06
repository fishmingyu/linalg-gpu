"""Shared-memory cyclic Jacobi local solver for B64 block Jacobi."""

from __future__ import annotations

import functools
import statistics

import torch

import submission as sub
from reference import check_implementation, generate_input
from research.e473_block_jacobi1024_math import round_robin
import research.e474_block_jacobi1024_tiled as tiled
from utils import clear_l2_cache


def source_for_sweeps(sweeps: int) -> tuple[str, str]:
    name = f"e475_local_jacobi128_s{sweeps}"
    source = rf'''
#include <cuda_runtime.h>

extern "C" __global__ __launch_bounds__(256, 1)
void {name}(
    const float* __restrict__ input,
    float* __restrict__ vectors,
    int batch) {{
  constexpr int N = 128;
  constexpr int PAIRS = 64;
  constexpr int SWEEPS = {sweeps};
  const int matrix = blockIdx.x;
  const int tid = threadIdx.x;
  if (matrix >= batch) return;
  extern __shared__ float storage[];
  float* a = storage;
  float* q = a + N * N;
  float* cosine = q + N * N;
  float* sine = cosine + PAIRS;
  int* order = reinterpret_cast<int*>(sine + PAIRS);
  int* next_order = order + N;
  const long long base = (long long)matrix * N * N;
  for (int index = tid; index < N * N; index += blockDim.x) {{
    const int row = index / N;
    const int column = index - row * N;
    a[index] = input[base + index];
    q[index] = row == column ? 1.0f : 0.0f;
  }}
  if (tid < N) order[tid] = tid;
  __syncthreads();

  #pragma unroll 1
  for (int sweep = 0; sweep < SWEEPS; ++sweep) {{
    #pragma unroll 1
    for (int round = 0; round < N - 1; ++round) {{
      if (tid < PAIRS) {{
        const int p = order[tid];
        const int r = order[N - 1 - tid];
        const float app = a[p * N + p];
        const float arr = a[r * N + r];
        const float apr = 0.5f * (a[p * N + r] + a[r * N + p]);
        float c = 1.0f;
        float s = 0.0f;
        const float threshold = 2.0e-7f * sqrtf(fabsf(app * arr));
        if (fabsf(apr) > threshold) {{
          const float tau = (arr - app) / (2.0f * apr);
          const float t = copysignf(
              1.0f / (fabsf(tau) + sqrtf(1.0f + tau * tau)), tau);
          c = rsqrtf(1.0f + t * t);
          s = t * c;
        }}
        cosine[tid] = c;
        sine[tid] = s;
      }}
      __syncthreads();

      // Right transform A <- A J.  Each (row,pair) owns two disjoint stores.
      for (int item = tid; item < N * PAIRS; item += blockDim.x) {{
        const int row = item / PAIRS;
        const int pair = item - row * PAIRS;
        const int p = order[pair];
        const int r = order[N - 1 - pair];
        const float c = cosine[pair];
        const float s = sine[pair];
        const float x = a[row * N + p];
        const float y = a[row * N + r];
        a[row * N + p] = fmaf(-s, y, c * x);
        a[row * N + r] = fmaf(s, x, c * y);
      }}
      __syncthreads();
      // Left transform A <- J^T A.
      for (int item = tid; item < N * PAIRS; item += blockDim.x) {{
        const int column = item / PAIRS;
        const int pair = item - column * PAIRS;
        const int p = order[pair];
        const int r = order[N - 1 - pair];
        const float c = cosine[pair];
        const float s = sine[pair];
        const float x = a[p * N + column];
        const float y = a[r * N + column];
        a[p * N + column] = fmaf(-s, y, c * x);
        a[r * N + column] = fmaf(s, x, c * y);
      }}
      __syncthreads();
      // Accumulate the same right transform in Q.
      for (int item = tid; item < N * PAIRS; item += blockDim.x) {{
        const int row = item / PAIRS;
        const int pair = item - row * PAIRS;
        const int p = order[pair];
        const int r = order[N - 1 - pair];
        const float c = cosine[pair];
        const float s = sine[pair];
        const float x = q[row * N + p];
        const float y = q[row * N + r];
        q[row * N + p] = fmaf(-s, y, c * x);
        q[row * N + r] = fmaf(s, x, c * y);
      }}
      __syncthreads();

      if (tid < N) {{
        if (tid == 0) next_order[tid] = order[tid];
        else if (tid == 1) next_order[tid] = order[N - 1];
        else next_order[tid] = order[tid - 1];
      }}
      __syncthreads();
      if (tid < N) order[tid] = next_order[tid];
      __syncthreads();
    }}
  }}
  for (int index = tid; index < N * N; index += blockDim.x)
    vectors[base + index] = q[index];
}}
'''
    return source, name


@functools.cache
def kernel(sweeps: int):
    source, name = source_for_sweeps(sweeps)
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source, name), name)


@torch.no_grad()
def local_jacobi(matrix: torch.Tensor, sweeps: int):
    output = torch.empty_like(matrix)
    kernel(sweeps).launch(
        (matrix.shape[0], 1, 1), (256, 1, 1),
        (matrix, output, matrix.shape[0]),
        shared_mem=(2 * 128 * 128 + 2 * 64 + 2 * 128) * 4,
    )
    return output


def make_local_solver(sweeps):
    def solve(packed, solver):
        flat = packed.flatten(0, 1).contiguous()
        rotations = local_jacobi(flat, sweeps)
        return rotations.reshape(packed.shape[0], tiled.PAIRS, 128, 128)
    return solve


def local_offdiag(matrix, vectors):
    transformed = vectors.mT @ matrix @ vectors
    diagonal = torch.diag_embed(transformed.diagonal(dim1=-2, dim2=-1))
    return ((transformed - diagonal).square().sum() /
            transformed.square().sum()).sqrt().item()


@torch.no_grad()
def main():
    data = generate_input(4, 1024, 2, 770044, "mixed")
    schedule = round_robin(16)
    pairs = schedule[0]
    left = torch.tensor([x[0] for x in pairs], device=data.device, dtype=torch.int32)
    right = torch.tensor([x[1] for x in pairs], device=data.device, dtype=torch.int32)
    packed = torch.empty((4, 8, 128, 128), device=data.device)
    tiled.pack_principal128[(32,)](
        data, left, right, packed,
        pairs=8, n=1024, local=128, num_warps=8, num_stages=1,
    )
    flat = packed.flatten(0, 1).contiguous()
    for sweeps in (1, 2, 4):
        vectors = local_jacobi(flat, sweeps)
        torch.cuda.synchronize()
        samples = []
        for _ in range(9):
            clear_l2_cache()
            begin, end = torch.cuda.Event(True), torch.cuda.Event(True)
            begin.record()
            local_jacobi(flat, sweeps)
            end.record()
            end.synchronize()
            samples.append(begin.elapsed_time(end))
        print(
            f"local sweeps={sweeps} median={statistics.median(samples):.6f} "
            f"off={local_offdiag(flat, vectors):.8g} samples={samples}",
            flush=True,
        )

    original_local_eigh = tiled.local_eigh
    for local_sweeps in (1, 2, 4):
        tiled.local_eigh = make_local_solver(local_sweeps)
        try:
            tiled.run(data, f"jacobi{local_sweeps}", 2, sweeps=8)
        finally:
            tiled.local_eigh = original_local_eigh


if __name__ == "__main__":
    main()
