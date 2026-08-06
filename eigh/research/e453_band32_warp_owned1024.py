"""One-warp-per-tile B32 bulge chase for n1024.

The reflector chain is owned by warp 0 and kept lane-distributed in registers.
After one CTA barrier, each of the 32 warps owns one independent diagonal and
neighbor tile.  This reduces the per-column synchronization count from O(32)
CTA barriers to two while preserving the exact Householder DAG.
"""

from __future__ import annotations

import functools
import statistics

import torch

import submission as sub
from reference import check_implementation
from research.e300_exact1024_band32 import tridiag_solve
from research.e437_exact1024_cluster4 import exact35
from research.e439_sparse_wy1024_tiling import complete_replay
from utils import clear_l2_cache


NAME = "e453_band32_warp_owned1024"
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

extern "C" __global__ __launch_bounds__(1024, 1)
void e453_band32_warp_owned1024(
    float* __restrict__ matrices,
    float* __restrict__ reflectors) {
  constexpr int N = 1024;
  constexpr int B = 32;
  constexpr int MAX_BLOCKS = 32;
  constexpr int STORAGE = 64;
  const int matrix_id = blockIdx.x;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const long long matrix_base = (long long)matrix_id * N * N;
  const long long reflector_base =
      (long long)matrix_id * N * MAX_BLOCKS * STORAGE;
  __shared__ float vectors[MAX_BLOCKS][B];

  for (int column = 0; column < N - 2; ++column) {
    const int remaining = N - column - 2;
    const int block_count = (remaining + B - 1) / B;
    const int first = column + 1;

    if (warp == 0) {
      const int first_length = min(B, N - first);
      float x = lane < first_length
          ? matrices[matrix_base + (long long)(first + lane) * N + column]
          : 0.0f;
      float norm2 = warp_sum(x * x);
      float alpha = lane == 0
          ? (x >= 0.0f ? -sqrtf(norm2) : sqrtf(norm2)) : 0.0f;
      alpha = __shfl_sync(0xffffffffu, alpha, 0);
      if (lane == 0) x -= alpha;
      norm2 = warp_sum(x * x);
      float inverse = lane == 0 && norm2 > 1.0e-40f
          ? rsqrtf(norm2) : 0.0f;
      inverse = __shfl_sync(0xffffffffu, inverse, 0);
      x *= inverse;
      vectors[0][lane] = x;
      reflectors[reflector_base
          + ((long long)column * MAX_BLOCKS) * STORAGE + lane] = x;

      float previous_v = x;
      #pragma unroll 1
      for (int block = 1; block < block_count; ++block) {
        const int previous = first + (block - 1) * B;
        const int support = previous + B;
        const int length = min(B, N - support);
        const float previous_v0 = __shfl_sync(
            0xffffffffu, previous_v, 0);
        float next_x = 0.0f;
        #pragma unroll
        for (int j = 0; j < B; ++j) {
          const float vj = __shfl_sync(
              0xffffffffu, previous_v, j);
          if (lane < length) {
            const float hcol = (j == 0 ? 1.0f : 0.0f)
                - 2.0f * vj * previous_v0;
            next_x = fmaf(
                matrices[matrix_base + (long long)(support + lane) * N
                    + previous + j],
                hcol,
                next_x);
          }
        }
        norm2 = warp_sum(next_x * next_x);
        alpha = lane == 0
            ? (next_x >= 0.0f ? -sqrtf(norm2) : sqrtf(norm2)) : 0.0f;
        alpha = __shfl_sync(0xffffffffu, alpha, 0);
        if (lane == 0) next_x -= alpha;
        norm2 = warp_sum(next_x * next_x);
        inverse = lane == 0 && norm2 > 1.0e-40f
            ? rsqrtf(norm2) : 0.0f;
        inverse = __shfl_sync(0xffffffffu, inverse, 0);
        next_x *= inverse;
        vectors[block][lane] = next_x;
        reflectors[reflector_base
            + ((long long)column * MAX_BLOCKS + block) * STORAGE + lane]
            = next_x;
        previous_v = next_x;
      }

      // Transform the structurally nonzero prefix row/column by H_0.
      float prefix = lane < first_length
          ? matrices[matrix_base + (long long)column * N + first + lane]
              * vectors[0][lane]
          : 0.0f;
      prefix = warp_sum(prefix);
      prefix = __shfl_sync(0xffffffffu, prefix, 0);
      if (lane < first_length) {
        const float updated = matrices[
            matrix_base + (long long)column * N + first + lane]
            - 2.0f * prefix * vectors[0][lane];
        matrices[matrix_base + (long long)column * N + first + lane]
            = updated;
        matrices[matrix_base + (long long)(first + lane) * N + column]
            = updated;
      }
    }
    __syncthreads();

    if (warp < block_count) {
      const int block = warp;
      const int support = first + block * B;
      const int length = min(B, N - support);
      const float vr = lane < length ? vectors[block][lane] : 0.0f;

      // H_k A_kk H_k.  One lane owns one complete output row.
      float row_dot = 0.0f;
      if (lane < length) {
        #pragma unroll
        for (int j = 0; j < B; ++j)
          if (j < length)
            row_dot = fmaf(
                matrices[matrix_base + (long long)(support + lane) * N
                    + support + j],
                vectors[block][j],
                row_dot);
      }
      float center = warp_sum(vr * row_dot);
      center = __shfl_sync(0xffffffffu, center, 0);
      const float wr = 2.0f * (row_dot - vr * center);
      #pragma unroll
      for (int j = 0; j < B; ++j) {
        const float row_dot_j = __shfl_sync(
            0xffffffffu, row_dot, j);
        if (lane < length && j < length) {
            const float wj = 2.0f * (row_dot_j
                - vectors[block][j] * center);
            matrices[matrix_base + (long long)(support + lane) * N
                + support + j] -= wr * vectors[block][j] + vr * wj;
        }
      }

      if (block + 1 < block_count) {
        const int next = support + B;
        const int next_length = min(B, N - next);
        const float next_vr = lane < next_length
            ? vectors[block + 1][lane] : 0.0f;
        float right_dot = 0.0f;
        if (lane < length) {
          #pragma unroll
          for (int j = 0; j < B; ++j)
            if (j < next_length)
              right_dot = fmaf(
                  matrices[matrix_base + (long long)(support + lane) * N
                      + next + j],
                  vectors[block + 1][j],
                  right_dot);
        }
        float left_dot = 0.0f;
        if (lane < next_length) {
          #pragma unroll
          for (int j = 0; j < B; ++j)
            if (j < length)
              left_dot = fmaf(
                  matrices[matrix_base + (long long)(next + lane) * N
                      + support + j],
                  vectors[block][j],
                  left_dot);
        }
        float cross = warp_sum(vr * right_dot);
        cross = __shfl_sync(0xffffffffu, cross, 0);
        if (lane < length) {
          #pragma unroll
          for (int j = 0; j < B; ++j) {
            if (j < next_length) {
              const float updated = matrices[
                  matrix_base + (long long)(support + lane) * N + next + j]
                  - 2.0f * vr
                      * __shfl_sync(0xffffffffu, left_dot, j)
                  - 2.0f * right_dot * vectors[block + 1][j]
                  + 4.0f * vr * cross * vectors[block + 1][j];
              matrices[matrix_base + (long long)(support + lane) * N
                  + next + j] = updated;
              matrices[matrix_base + (long long)(next + j) * N
                  + support + lane] = updated;
            }
          }
        }
      }
    }
    __syncthreads();
  }
}
'''


@functools.cache
def kernel():
    return sub.CUDAKernel(sub._fast_nvrtc_compile(SOURCE, NAME), NAME)


@torch.no_grad()
def reduce(matrix: torch.Tensor):
    output = matrix.clone()
    reflectors = torch.empty(
        (matrix.shape[0], 1024, 32, 64),
        device=matrix.device,
        dtype=torch.float32,
    )
    kernel().launch(
        (matrix.shape[0], 1, 1),
        (1024, 1, 1),
        (output, reflectors),
    )
    return output, reflectors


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
def exact(matrix: torch.Tensor):
    band, panels = sub.dense_to_band32(
        matrix, precision="tf32x3", save_panels=True
    )
    tridiagonal, reflectors = reduce(band)
    vectors, values = tridiag_solve(tridiagonal, steps=30)
    vectors = complete_replay(vectors, reflectors, 32, 2, 2)
    vectors = sub.dense_panel_backtransform(
        vectors, panels, precision="highest"
    )
    return vectors, values


@torch.no_grad()
def main():
    matrix = exact35()
    band, _ = sub.dense_to_band32(
        matrix, precision="tf32x3", save_panels=False
    )
    reduction_median, reduction_samples = timed(lambda: reduce(band))
    tridiagonal, reflectors = reduce(band)
    outside = tridiagonal.clone()
    rows = torch.arange(1024, device=matrix.device)[:, None]
    columns = torch.arange(1024, device=matrix.device)[None, :]
    outside.masked_fill_((rows - columns).abs() <= 1, 0.0)
    print(
        f"reduction median={reduction_median:.4f} "
        f"samples={reduction_samples} outside_max={float(outside.abs().amax()):.6g}",
        flush=True,
    )
    complete_median, complete_samples = timed(lambda: exact(matrix), repeats=5)
    output = exact(matrix)
    print(
        f"complete median={complete_median:.4f} samples={complete_samples} "
        f"check={check_implementation(matrix, output)}",
        flush=True,
    )


if __name__ == "__main__":
    main()
