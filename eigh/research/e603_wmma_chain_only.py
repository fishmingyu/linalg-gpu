"""E603: two-warp TF32-WMMA prototype for E549 reflector-chain matvecs."""

from __future__ import annotations

from functools import cache
from pathlib import Path
import statistics
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import submission as sub
from research.e594_band63_chase1024 import common_band, exact_input
from utils import clear_l2_cache


NAME = "research_e603_wmma_tf32_chain_only"
SOURCE = r"""
#include <cuda_runtime.h>
#include <cooperative_groups.h>
#include <mma.h>
namespace cg = cooperative_groups;
namespace wmma = nvcuda::wmma;

static __device__ __forceinline__ float warp_sum(float value) {
  value += __shfl_down_sync(0xffffffffu, value, 16);
  value += __shfl_down_sync(0xffffffffu, value, 8);
  value += __shfl_down_sync(0xffffffffu, value, 4);
  value += __shfl_down_sync(0xffffffffu, value, 2);
  value += __shfl_down_sync(0xffffffffu, value, 1);
  return value;
}

static __device__ __forceinline__ void pair_sync() {
  asm volatile("bar.sync 1, 64;" ::: "memory");
}

extern "C" __global__ __cluster_dims__(4, 1, 1)
void research_e603_wmma_tf32_chain_only(
    const float* __restrict__ matrices,
    float* __restrict__ reflectors) {
  constexpr int n = 1024;
  constexpr int bandwidth = 32;
  constexpr int max_blocks = 32;
  constexpr int storage_band = 64;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  cg::cluster_group cluster = cg::this_cluster();
  const int rank = cluster.block_rank();
  const int batch = blockIdx.x / 4;
  const long long matrix_base = (long long)batch * n * n;
  const long long reflector_base =
      (long long)batch * n * max_blocks * storage_band;

  __shared__ float vectors[max_blocks][storage_band];
  __shared__ __align__(128) float a_tile[32][32];
  __shared__ __align__(128) float b_tile[32][16];
  __shared__ __align__(128) float c_tile[2][16][16];

  for (int output_column = 0; output_column < n - 2; ++output_column) {
    const int remaining = n - output_column - 2;
    const int block_count = (remaining + bandwidth - 1) / bandwidth;
    const int first_support = output_column + 1;

    if (warp == 0) {
      const int length = min(bandwidth, n - first_support);
      float x = lane < length
          ? matrices[matrix_base + (long long)(first_support + lane) * n
                     + output_column]
          : 0.0f;
      float norm2 = warp_sum(x * x);
      float alpha = lane == 0
          ? (x >= 0.0f ? -sqrtf(norm2) : sqrtf(norm2)) : 0.0f;
      alpha = __shfl_sync(0xffffffffu, alpha, 0);
      if (lane == 0) x -= alpha;
      norm2 = warp_sum(x * x);
      float inverse_norm = lane == 0 && norm2 > 1.0e-40f
          ? rsqrtf(norm2) : 0.0f;
      inverse_norm = __shfl_sync(0xffffffffu, inverse_norm, 0);
      x *= inverse_norm;
      vectors[0][lane] = x;
      if (rank == 0)
        reflectors[reflector_base
                   + (long long)output_column * max_blocks * storage_band
                   + lane] = x;
    }
    if (warp < 2) pair_sync();

    for (int block = 1; block < block_count; ++block) {
      const int previous_start = first_support + (block - 1) * bandwidth;
      const int support_start = previous_start + bandwidth;
      const int length = min(bandwidth, n - support_start);
      if (warp < 2) {
        for (int index = tid; index < 32 * 32; index += 64) {
          const int row = index >> 5;
          const int column = index & 31;
          a_tile[row][column] = row < length
              ? matrices[matrix_base
                         + (long long)(support_start + row) * n
                         + previous_start + column]
              : 0.0f;
        }
        for (int index = tid; index < 32 * 16; index += 64) {
          const int inner = index >> 4;
          const float value = (inner == 0 ? 1.0f : 0.0f)
              - 2.0f * vectors[block - 1][inner]
                  * vectors[block - 1][0];
          b_tile[inner][index & 15] = value;
        }
        pair_sync();

        wmma::fragment<wmma::matrix_a, 16, 16, 8,
                       wmma::precision::tf32, wmma::row_major> a;
        wmma::fragment<wmma::matrix_b, 16, 16, 8,
                       wmma::precision::tf32, wmma::row_major> b;
        wmma::fragment<wmma::accumulator, 16, 16, 8, float> c;
        wmma::fill_fragment(c, 0.0f);
        #pragma unroll
        for (int inner = 0; inner < 32; inner += 8) {
          wmma::load_matrix_sync(a, &a_tile[warp * 16][inner], 32);
          wmma::load_matrix_sync(b, &b_tile[inner][0], 16);
          wmma::mma_sync(c, a, b, c);
        }
        wmma::store_matrix_sync(
            &c_tile[warp][0][0], c, 16, wmma::mem_row_major);
        pair_sync();

        if (warp == 0) {
          float x = lane < length
              ? (lane < 16 ? c_tile[0][lane][0]
                           : c_tile[1][lane - 16][0])
              : 0.0f;
          float norm2 = warp_sum(x * x);
          float alpha = lane == 0
              ? (x >= 0.0f ? -sqrtf(norm2) : sqrtf(norm2)) : 0.0f;
          alpha = __shfl_sync(0xffffffffu, alpha, 0);
          if (lane == 0) x -= alpha;
          norm2 = warp_sum(x * x);
          float inverse_norm = lane == 0 && norm2 > 1.0e-40f
              ? rsqrtf(norm2) : 0.0f;
          inverse_norm = __shfl_sync(0xffffffffu, inverse_norm, 0);
          x *= inverse_norm;
          vectors[block][lane] = x;
          if (rank == 0)
            reflectors[reflector_base
                       + ((long long)output_column * max_blocks + block)
                           * storage_band
                       + lane] = x;
        }
        pair_sync();
      }
    }
    cluster.sync();
  }
}
"""


@cache
def kernel() -> sub.CUDAKernel:
    return sub.CUDAKernel(sub._fast_nvrtc_compile(SOURCE, NAME), NAME)


@torch.no_grad()
def chain(matrix: torch.Tensor):
    reflectors = torch.empty(
        (matrix.shape[0], 1024, 32, 64),
        device=matrix.device,
        dtype=torch.float32,
    )
    kernel().launch(
        (matrix.shape[0] * 4, 1, 1),
        (1024, 1, 1),
        (matrix, reflectors),
    )
    return reflectors


def timed(function) -> float:
    clear_l2_cache()
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    begin.record()
    result = function()
    end.record()
    end.synchronize()
    elapsed = float(begin.elapsed_time(end))
    del result
    return elapsed


@torch.no_grad()
def main() -> None:
    band = common_band(exact_input())
    production_tri, production_reflectors = (
        sub._e549_band32_to_tridiagonal_n1024(band[:1].contiguous())
    )
    candidate_reflectors = chain(band[:1].contiguous())
    first_column_difference = float(
        (candidate_reflectors[:, 0]
         - production_reflectors[:, 0]).abs().max().item()
    )
    print(
        {"first_column_reflector_max_abs": first_column_difference},
        flush=True,
    )
    del production_tri, production_reflectors, candidate_reflectors
    for batch in (1, 31):
        local = band[:batch].contiguous()
        for _ in range(3):
            chain(local)
        samples = [timed(lambda: chain(local)) for _ in range(16)]
        print(
            {"batch": batch, "median_ms": statistics.median(samples),
             "minimum_ms": min(samples), "samples_ms": samples},
            flush=True,
        )


if __name__ == "__main__":
    main()
