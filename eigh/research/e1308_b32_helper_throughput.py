"""Throughput floor for 28 persistent B32 far-update helper CTAs.

Each CTA owns one matrix and applies the exact lower-authoritative diagonal
and cross-tile arithmetic for blocks 8--11 over the 510-column main phase.
This deliberately measures only the useful helper work; queue publication,
ready waits, and the primary-kernel skip protocol are excluded.  If this core
does not fit under the 11.24 ms production main, the full design is dead.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import statistics

import torch

import submission as sub
from research import e929_mixed1024_wavefront_b32 as route
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "1486741225c9411a05ddab70ad437f951248459dc765375da1257b6b30f5bed4"
OUTPUT = ROOT / "results/e1308_b32_helper_throughput.json"
NAME = "e1308_b32_four_far_updates_persistent28"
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
void e1308_b32_four_far_updates_persistent28(
    float* __restrict__ matrices,
    const float* __restrict__ reflectors) {
  constexpr int N = 1024;
  constexpr int MAX_BLOCKS = 32;
  constexpr int STORAGE = 64;
  constexpr int END = 510;
  const int matrix = blockIdx.x;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int subgroup = warp >> 3;
  const int local_warp = warp & 7;
  const long long matrix_base = (long long)matrix * N * N;
  const long long reflector_base =
      (long long)matrix * N * MAX_BLOCKS * STORAGE;
  __shared__ float vectors[4][2][32];
  __shared__ float diagonal_tile[4][32][33];
  __shared__ float lower_tile[4][32][33];
  __shared__ float left_projection[4][32];
  __shared__ float right_projection[4][32];
  __shared__ float scalar[4];

  #pragma unroll 1
  for (int output_column = 0; output_column < END; ++output_column) {
    const int block = 8 + subgroup;
    const int first_support = output_column + 1;
    const int support_start = first_support + block * 32;
    const int next_start = support_start + 32;

    if (local_warp == 0) {
      const long long base = reflector_base
          + ((long long)output_column * MAX_BLOCKS + block) * STORAGE;
      vectors[subgroup][0][lane] = reflectors[base + lane];
      vectors[subgroup][1][lane] = reflectors[base + STORAGE + lane];
    }
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
      const int row = local_warp + q * 8;
      diagonal_tile[subgroup][row][lane] = matrices[
          matrix_base + (long long)(support_start + row) * N
          + support_start + lane];
      lower_tile[subgroup][row][lane] = matrices[
          matrix_base + (long long)(next_start + row) * N
          + support_start + lane];
    }
    __syncthreads();

    for (int row = local_warp; row < 32; row += 8) {
      float dot = 0.0f;
      for (int j = lane; j < 32; j += 32) {
        const float tile_value = diagonal_tile[subgroup]
            [row > j ? row : j][row > j ? j : row];
        dot += tile_value * vectors[subgroup][0][j];
      }
      dot = warp_sum(dot);
      if (lane == 0) right_projection[subgroup][row] = dot;
    }
    __syncthreads();
    if (local_warp == 0) {
      float projection = vectors[subgroup][0][lane]
          * right_projection[subgroup][lane];
      projection = warp_sum(projection);
      if (lane == 0) scalar[subgroup] = projection;
    }
    __syncthreads();
    const float diagonal_scalar = scalar[subgroup];
    for (int row = local_warp; row < 32; row += 8) {
      const float u_row = vectors[subgroup][0][row];
      const float w_row = 2.0f * (right_projection[subgroup][row]
          - u_row * diagonal_scalar);
      const int j = lane;
      const float w_j = 2.0f * (right_projection[subgroup][j]
          - vectors[subgroup][0][j] * diagonal_scalar);
      const float tile_value = diagonal_tile[subgroup]
          [row > j ? row : j][row > j ? j : row];
      matrices[matrix_base + (long long)(support_start + row) * N
          + support_start + j] = tile_value
          - (w_row * vectors[subgroup][0][j] + u_row * w_j);
    }
    __syncthreads();

    for (int row = local_warp; row < 32; row += 8) {
      float dot = lower_tile[subgroup][lane][row]
          * vectors[subgroup][1][lane];
      dot = warp_sum(dot);
      if (lane == 0) right_projection[subgroup][row] = dot;
    }
    for (int row = local_warp; row < 32; row += 8) {
      float dot = lower_tile[subgroup][row][lane]
          * vectors[subgroup][0][lane];
      dot = warp_sum(dot);
      if (lane == 0) left_projection[subgroup][row] = dot;
    }
    __syncthreads();
    if (local_warp == 0) {
      float cross = vectors[subgroup][0][lane]
          * right_projection[subgroup][lane];
      cross = warp_sum(cross);
      if (lane == 0) scalar[subgroup] = cross;
    }
    __syncthreads();
    const float cross_scalar = scalar[subgroup];
    for (int row = local_warp; row < 32; row += 8) {
      const int j = lane;
      const float updated = lower_tile[subgroup][row][j]
          - 2.0f * left_projection[subgroup][row]
              * vectors[subgroup][0][j]
          - 2.0f * vectors[subgroup][1][row]
              * right_projection[subgroup][j]
          + 4.0f * vectors[subgroup][1][row] * cross_scalar
              * vectors[subgroup][0][j];
      matrices[matrix_base + (long long)(next_start + row) * N
          + support_start + j] = updated;
    }
    __syncthreads();
  }
}
'''


def digest() -> str:
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


@sub.memo(maxsize=1)
def kernel():
    return sub.CUDAKernel(sub._fast_nvrtc_compile(SOURCE, NAME), NAME)


@torch.no_grad()
def run(matrix: torch.Tensor, reflectors: torch.Tensor):
    kernel().launch((28, 1, 1), (1024, 1, 1), (matrix, reflectors))
    return matrix


def elapsed(function) -> float:
    clear_l2_cache()
    begin, end = torch.cuda.Event(True), torch.cuda.Event(True)
    begin.record()
    output = function()
    end.record()
    end.synchronize()
    del output
    return float(begin.elapsed_time(end))


@torch.no_grad()
def main() -> None:
    if digest() != EXPECTED:
        raise RuntimeError(digest())
    data = route.matrix_for()
    band = route.common_band(data)
    _, reflectors = sub._e549_band32_to_tridiagonal_n1024(band)
    scratch = band.clone()
    for _ in range(4):
        run(scratch, reflectors)
    torch.cuda.synchronize()
    samples = [elapsed(lambda: run(scratch, reflectors)) for _ in range(24)]
    median = statistics.median(samples)
    main_ms = 11.238176
    result = {
        "experiment": "E1308 persistent28 four-far-block throughput floor",
        "submission_sha256": EXPECTED,
        "helper_ctas": 28,
        "threads_per_cta": 1024,
        "columns": 510,
        "blocks_per_column_per_cta": 4,
        "block_updates": 28 * 510 * 4,
        "samples_ms": samples,
        "median_ms": median,
        "production_main_ncu_ms": main_ms,
        "fits_under_main": median < main_ms,
        "headroom_ms": main_ms - median,
        "ideal_primary_work_fraction_removed": 57120 / 386880,
        "ideal_primary_saving_ms": main_ms * 57120 / 386880,
        "excluded": [
            "PDL launch and ready-word polling",
            "primary skip and global completion protocol",
            "rotating three unassisted matrices per column",
        ],
        "decision": "BUILD_PROTOCOL" if median < 0.85 * main_ms else "NO_GO",
        "submission_sha256_at_finish": digest(),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
