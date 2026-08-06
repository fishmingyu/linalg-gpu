"""Cluster4 B32 chase with one 4-warp group per owned tile.

Each CTA owns eight non-overlapping band blocks.  Eight independent 128-thread
groups process those blocks concurrently, replacing six full-CTA barriers per
tile with group-local barriers.  Rank zero builds the serial reflector chain
with one 256-thread group; a single cluster barrier publishes the complete
chain and closes each output-column wavefront.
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


NAME = "e454_band32_cluster4_warpgroups"
SOURCE = r'''
#include <cuda_runtime.h>
#include <cooperative_groups.h>
namespace cg = cooperative_groups;

static __device__ __forceinline__ float warp_sum(float value) {
  value += __shfl_down_sync(0xffffffffu, value, 16);
  value += __shfl_down_sync(0xffffffffu, value, 8);
  value += __shfl_down_sync(0xffffffffu, value, 4);
  value += __shfl_down_sync(0xffffffffu, value, 2);
  value += __shfl_down_sync(0xffffffffu, value, 1);
  return value;
}

static __device__ __forceinline__ void group_sync(int barrier_id) {
  asm volatile("bar.sync %0, 128;" :: "r"(barrier_id) : "memory");
}

extern "C" __global__ __cluster_dims__(4, 1, 1) __launch_bounds__(1024, 1)
void e454_band32_cluster4_warpgroups(
    float* __restrict__ matrices,
    float* __restrict__ reflectors) {
  constexpr int N = 1024;
  constexpr int B = 32;
  constexpr int MAX_BLOCKS = 32;
  constexpr int STORAGE = 64;
  cg::cluster_group cluster = cg::this_cluster();
  const int rank = cluster.block_rank();
  const int matrix_id = blockIdx.x >> 2;
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int tile_id = threadIdx.x >> 7;
  const int tile_warp = (threadIdx.x & 127) >> 5;
  const int barrier_id = tile_id + 1;
  const long long matrix_base = (long long)matrix_id * N * N;
  const long long reflector_base =
      (long long)matrix_id * N * MAX_BLOCKS * STORAGE;

  __shared__ float vectors[MAX_BLOCKS][B];
  __shared__ float projection0[8][B];
  __shared__ float projection1[8][B];
  __shared__ float scalars[8];
  float* vectors0 = cluster.map_shared_rank(&vectors[0][0], 0);

  for (int column = 0; column < N - 2; ++column) {
    const int remaining = N - column - 2;
    const int block_count = (remaining + B - 1) / B;
    const int first = column + 1;

    if (rank == 0) {
      if (warp == 0) {
        const int length = min(B, N - first);
        float x = lane < length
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
      }
      __syncthreads();

      #pragma unroll 1
      for (int block = 1; block < block_count; ++block) {
        const int previous = first + (block - 1) * B;
        const int support = previous + B;
        const int length = min(B, N - support);
        for (int row = warp; row < length; row += 32) {
          float dot = 0.0f;
          #pragma unroll
          for (int j = lane; j < B; j += 32) {
            const float hcol = (j == 0 ? 1.0f : 0.0f)
                - 2.0f * vectors[block - 1][j]
                    * vectors[block - 1][0];
            dot = fmaf(
                matrices[matrix_base + (long long)(support + row) * N
                    + previous + j],
                hcol,
                dot);
          }
          dot = warp_sum(dot);
          if (lane == 0) vectors[block][row] = dot;
        }
        __syncthreads();
        if (warp == 0) {
          float x = lane < length ? vectors[block][lane] : 0.0f;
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
          vectors[block][lane] = x;
          reflectors[reflector_base
              + ((long long)column * MAX_BLOCKS + block) * STORAGE + lane]
              = x;
        }
        __syncthreads();
      }

      if (warp == 0) {
        const int length = min(B, N - first);
        float dot = lane < length
            ? matrices[matrix_base + (long long)column * N + first + lane]
                * vectors[0][lane]
            : 0.0f;
        dot = warp_sum(dot);
        dot = __shfl_sync(0xffffffffu, dot, 0);
        if (lane < length) {
          const float updated = matrices[
              matrix_base + (long long)column * N + first + lane]
              - 2.0f * dot * vectors[0][lane];
          matrices[matrix_base + (long long)column * N + first + lane]
              = updated;
          matrices[matrix_base + (long long)(first + lane) * N + column]
              = updated;
        }
      }
    }
    cluster.sync();

    const int owned_block = rank + 4 * tile_id;
    if (owned_block < block_count) {
      const int support = first + owned_block * B;
      const int length = min(B, N - support);
      const float* vector = vectors0 + owned_block * B;

      for (int row = tile_warp; row < length; row += 4) {
        float dot = 0.0f;
        for (int j = lane; j < length; j += 32)
          dot = fmaf(
              matrices[matrix_base + (long long)(support + row) * N
                  + support + j],
              vector[j],
              dot);
        dot = warp_sum(dot);
        if (lane == 0) projection0[tile_id][row] = dot;
      }
      group_sync(barrier_id);
      if (tile_warp == 0) {
        float value = lane < length
            ? vector[lane] * projection0[tile_id][lane] : 0.0f;
        value = warp_sum(value);
        if (lane == 0) scalars[tile_id] = value;
      }
      group_sync(barrier_id);
      const float center = scalars[tile_id];
      for (int row = tile_warp; row < length; row += 4) {
        const float vr = vector[row];
        const float wr = 2.0f * (
            projection0[tile_id][row] - vr * center);
        for (int j = lane; j < length; j += 32) {
          const float wj = 2.0f * (
              projection0[tile_id][j] - vector[j] * center);
          matrices[matrix_base + (long long)(support + row) * N
              + support + j] -= wr * vector[j] + vr * wj;
        }
      }
      group_sync(barrier_id);

      if (owned_block + 1 < block_count) {
        const int next = support + B;
        const int next_length = min(B, N - next);
        const float* next_vector = vectors0 + (owned_block + 1) * B;
        for (int row = tile_warp; row < length; row += 4) {
          float dot = 0.0f;
          for (int j = lane; j < next_length; j += 32)
            dot = fmaf(
                matrices[matrix_base + (long long)(support + row) * N
                    + next + j],
                next_vector[j],
                dot);
          dot = warp_sum(dot);
          if (lane == 0) projection0[tile_id][row] = dot;
        }
        for (int row = tile_warp; row < next_length; row += 4) {
          float dot = 0.0f;
          for (int j = lane; j < length; j += 32)
            dot = fmaf(
                matrices[matrix_base + (long long)(next + row) * N
                    + support + j],
                vector[j],
                dot);
          dot = warp_sum(dot);
          if (lane == 0) projection1[tile_id][row] = dot;
        }
        group_sync(barrier_id);
        if (tile_warp == 0) {
          float value = lane < length
              ? vector[lane] * projection0[tile_id][lane] : 0.0f;
          value = warp_sum(value);
          if (lane == 0) scalars[tile_id] = value;
        }
        group_sync(barrier_id);
        const float cross = scalars[tile_id];
        for (int row = tile_warp; row < length; row += 4) {
          for (int j = lane; j < next_length; j += 32) {
            const float updated = matrices[
                matrix_base + (long long)(support + row) * N + next + j]
                - 2.0f * vector[row] * projection1[tile_id][j]
                - 2.0f * projection0[tile_id][row] * next_vector[j]
                + 4.0f * vector[row] * cross * next_vector[j];
            matrices[matrix_base + (long long)(support + row) * N
                + next + j] = updated;
            matrices[matrix_base + (long long)(next + j) * N
                + support + row] = updated;
          }
        }
      }
    }
    cluster.sync();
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
        (matrix.shape[0] * 4, 1, 1),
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
    tridiagonal, _ = reduce(band)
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
