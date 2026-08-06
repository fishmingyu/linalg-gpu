"""WMMA TF32x3 fused double-sided B64 Jacobi transform.

For one round, E474 materializes ``A @ R`` globally and then launches
``R.T @ (...)``.  This kernel assigns one CTA to each 128x128 pair tile and
keeps the intermediate tile in shared memory, computing
``R_i.T @ A_ij @ R_j`` without the global right-transform matrix.  Local EVD
and the separate Q right transform remain exactly E474's implementation.
"""

from __future__ import annotations

import functools
import json
import statistics
from pathlib import Path

import torch

import submission as sub
from reference import generate_input
from research.e437_exact1024_cluster4 import exact35
from research.e473_block_jacobi1024_math import round_robin
import research.e474_block_jacobi1024_tiled as tiled
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
NAME = "bw445_jacobi_fused_double128_tf32x3"
N = 1024
PAIRS = 8
LOCAL = 128
SHARED_BYTES = 3 * LOCAL * LOCAL * 4


SOURCE = r'''
#include <cuda_runtime.h>
#include <mma.h>
using namespace nvcuda;

template <class Fragment>
__device__ __forceinline__ void split_tf32(Fragment& high, Fragment& low) {
  #pragma unroll
  for (int item = 0; item < high.num_elements; ++item) {
    const float value = high.x[item];
    const float head = wmma::__float_to_tf32(value);
    high.x[item] = head;
    low.x[item] = wmma::__float_to_tf32(value - head);
  }
}

extern "C" __global__ __launch_bounds__(256, 1)
void bw445_jacobi_fused_double128_tf32x3(
    const float* __restrict__ matrix,
    const float* __restrict__ rotations,
    const int* __restrict__ left_blocks,
    const int* __restrict__ right_blocks,
    float* __restrict__ output,
    int batch) {
  constexpr int N = 1024;
  constexpr int LOCAL = 128;
  constexpr int PAIRS = 8;
  constexpr int WARPS = 8;
  const int tile = blockIdx.x;
  const int matrix_id = tile / (PAIRS * PAIRS);
  if (matrix_id >= batch) return;
  const int local_tile = tile - matrix_id * PAIRS * PAIRS;
  const int pair_row = local_tile / PAIRS;
  const int pair_column = local_tile - pair_row * PAIRS;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;

  extern __shared__ __align__(32) float storage[];
  float* a = storage;
  float* rotation = a + LOCAL * LOCAL;
  float* product = rotation + LOCAL * LOCAL;

  const int left_i = left_blocks[pair_row];
  const int right_i = right_blocks[pair_row];
  const int left_j = left_blocks[pair_column];
  const int right_j = right_blocks[pair_column];
  const long long matrix_base = (long long)matrix_id * N * N;
  const long long rotation_base =
      ((long long)matrix_id * PAIRS + pair_column) * LOCAL * LOCAL;

  for (int index = tid; index < LOCAL * LOCAL; index += blockDim.x) {
    const int row = index / LOCAL;
    const int column = index - row * LOCAL;
    const int global_row = row < 64
        ? left_i * 64 + row : right_i * 64 + row - 64;
    const int global_column = column < 64
        ? left_j * 64 + column : right_j * 64 + column - 64;
    a[index] = matrix[matrix_base + (long long)global_row * N + global_column];
    rotation[index] = rotations[rotation_base + index];
  }
  __syncthreads();

  // C_ij = A_ij R_j.  Each warp owns eight 16x16 output tiles.
  for (int job = warp; job < 64; job += WARPS) {
    const int tile_row = job >> 3;
    const int tile_column = job & 7;
    const int row = tile_row * 16;
    const int column = tile_column * 16;
    wmma::fragment<wmma::accumulator, 16, 16, 8, float> accumulator;
    wmma::fill_fragment(accumulator, 0.0f);
    #pragma unroll
    for (int k = 0; k < LOCAL; k += 8) {
      wmma::fragment<wmma::matrix_a, 16, 16, 8,
                     wmma::precision::tf32, wmma::row_major> ah, al;
      wmma::fragment<wmma::matrix_b, 16, 16, 8,
                     wmma::precision::tf32, wmma::row_major> bh, bl;
      wmma::load_matrix_sync(ah, a + row * LOCAL + k, LOCAL);
      al = ah;
      wmma::load_matrix_sync(bh, rotation + k * LOCAL + column, LOCAL);
      bl = bh;
      split_tf32(ah, al);
      split_tf32(bh, bl);
      wmma::mma_sync(accumulator, ah, bh, accumulator);
      wmma::mma_sync(accumulator, al, bh, accumulator);
      wmma::mma_sync(accumulator, ah, bl, accumulator);
    }
    wmma::store_matrix_sync(
        product + row * LOCAL + column,
        accumulator,
        LOCAL,
        wmma::mem_row_major);
  }
  __syncthreads();

  // Replace A storage with R_i after C is complete.
  const long long left_rotation_base =
      ((long long)matrix_id * PAIRS + pair_row) * LOCAL * LOCAL;
  for (int index = tid; index < LOCAL * LOCAL; index += blockDim.x)
    a[index] = rotations[left_rotation_base + index];
  __syncthreads();

  // Output = R_i.T C_ij.  Sixteen-row tiles never cross the 64-column
  // physical block boundary, so the WMMA store is globally contiguous.
  for (int job = warp; job < 64; job += WARPS) {
    const int tile_row = job >> 3;
    const int tile_column = job & 7;
    const int local_row = tile_row * 16;
    const int local_column = tile_column * 16;
    wmma::fragment<wmma::accumulator, 16, 16, 8, float> accumulator;
    wmma::fill_fragment(accumulator, 0.0f);
    #pragma unroll
    for (int k = 0; k < LOCAL; k += 8) {
      wmma::fragment<wmma::matrix_a, 16, 16, 8,
                     wmma::precision::tf32, wmma::col_major> ah, al;
      wmma::fragment<wmma::matrix_b, 16, 16, 8,
                     wmma::precision::tf32, wmma::row_major> bh, bl;
      wmma::load_matrix_sync(ah, a + k * LOCAL + local_row, LOCAL);
      al = ah;
      wmma::load_matrix_sync(
          bh, product + k * LOCAL + local_column, LOCAL);
      bl = bh;
      split_tf32(ah, al);
      split_tf32(bh, bl);
      wmma::mma_sync(accumulator, ah, bh, accumulator);
      wmma::mma_sync(accumulator, al, bh, accumulator);
      wmma::mma_sync(accumulator, ah, bl, accumulator);
    }
    const int global_row = local_row < 64
        ? left_i * 64 + local_row : right_i * 64 + local_row - 64;
    const int global_column = local_column < 64
        ? left_j * 64 + local_column : right_j * 64 + local_column - 64;
    wmma::store_matrix_sync(
        output + matrix_base + (long long)global_row * N + global_column,
        accumulator,
        N,
        wmma::mem_row_major);
  }
}
'''


@functools.cache
def kernel():
    return sub.CUDAKernel(sub._fast_nvrtc_compile(SOURCE, NAME), NAME)


@torch.no_grad()
def fused_double(
    matrix: torch.Tensor,
    rotations: torch.Tensor,
    left: torch.Tensor,
    right: torch.Tensor,
):
    output = torch.empty_like(matrix)
    kernel().launch(
        (matrix.shape[0] * PAIRS * PAIRS, 1, 1),
        (256, 1, 1),
        (matrix, rotations, left, right, output, matrix.shape[0]),
        shared_mem=SHARED_BYTES,
    )
    return output


def pair_tensors(pairs, device):
    left = torch.tensor(
        [pair[0] for pair in pairs], device=device, dtype=torch.int32
    )
    right = torch.tensor(
        [pair[1] for pair in pairs], device=device, dtype=torch.int32
    )
    return left, right


@torch.no_grad()
def rotations_for(matrix: torch.Tensor, pairs):
    left, right = pair_tensors(pairs, matrix.device)
    packed = torch.empty(
        (matrix.shape[0], PAIRS, LOCAL, LOCAL), device=matrix.device
    )
    tiled.pack_principal128[(matrix.shape[0] * PAIRS,)](
        matrix,
        left,
        right,
        packed,
        pairs=PAIRS,
        n=N,
        local=LOCAL,
        num_warps=8,
        num_stages=1,
    )
    return tiled.local_eigh(packed, "torch"), left, right


@torch.no_grad()
def baseline_double(matrix, rotations, left, right):
    intermediate = torch.empty_like(matrix)
    grid = (matrix.shape[0], PAIRS, N // 64)
    tiled.transform_columns128[grid](
        matrix, rotations, left, right, intermediate,
        pairs=PAIRS, n=N, local=LOCAL, row_tile=64,
        precision=2, num_warps=8, num_stages=2,
    )
    output = torch.empty_like(matrix)
    tiled.transform_rows128[grid](
        intermediate, rotations, left, right, output,
        pairs=PAIRS, n=N, local=LOCAL, column_tile=64,
        precision=2, num_warps=8, num_stages=2,
    )
    return output


@torch.no_grad()
def candidate_round(matrix, vectors, pairs):
    rotations, left, right = rotations_for(matrix, pairs)
    next_matrix = fused_double(matrix, rotations, left, right)
    next_vectors = torch.empty_like(vectors)
    grid = (matrix.shape[0], PAIRS, N // 64)
    tiled.transform_columns128[grid](
        vectors, rotations, left, right, next_vectors,
        pairs=PAIRS, n=N, local=LOCAL, row_tile=64,
        precision=2, num_warps=8, num_stages=2,
    )
    return next_matrix, next_vectors


def timed(function, repeats=9):
    for _ in range(3):
        function()
    torch.cuda.synchronize()
    samples = []
    for _ in range(repeats):
        clear_l2_cache()
        begin = torch.cuda.Event(True); end = torch.cuda.Event(True)
        begin.record(); output = function(); end.record(); end.synchronize()
        samples.append(begin.elapsed_time(end)); del output
    return statistics.median(samples), samples


@torch.no_grad()
def evaluate(matrix: torch.Tensor, label: str):
    pairs = round_robin(16)[0]
    rotations, left, right = rotations_for(matrix, pairs)
    reference = baseline_double(matrix, rotations, left, right)
    candidate = fused_double(matrix, rotations, left, right)
    torch.cuda.synchronize()
    difference = candidate - reference
    baseline_ms, baseline_samples = timed(
        lambda: baseline_double(matrix, rotations, left, right)
    )
    fused_ms, fused_samples = timed(
        lambda: fused_double(matrix, rotations, left, right)
    )
    identity = torch.eye(N, device=matrix.device).expand(
        matrix.shape[0], -1, -1
    ).clone()
    round_ms, round_samples = timed(
        lambda: candidate_round(matrix, identity, pairs)
    )
    return {
        "label": label,
        "batch": matrix.shape[0],
        "numerical": {
            "max_abs_vs_two_pass": float(difference.abs().amax()),
            "relative_fro_vs_two_pass": float(
                torch.linalg.vector_norm(difference)
                / torch.linalg.vector_norm(reference).clamp_min(1.0e-30)
            ),
            "symmetry_max": float((candidate - candidate.mT).abs().amax()),
            "finite": bool(torch.isfinite(candidate).all()),
        },
        "double_transform": {
            "baseline_median_ms": baseline_ms,
            "candidate_median_ms": fused_ms,
            "speedup": baseline_ms / fused_ms,
            "baseline_samples_ms": baseline_samples,
            "candidate_samples_ms": fused_samples,
        },
        "full_round_candidate": {
            "median_ms": round_ms,
            "samples_ms": round_samples,
            "projected_5_sweeps_ms": round_ms * 15 * 5,
            "projected_6_sweeps_ms": round_ms * 15 * 6,
        },
    }


@torch.no_grad()
def main() -> None:
    current = int(torch.cuda.current_stream().cuda_stream)
    default = int(torch.cuda.default_stream().cuda_stream)
    if current != default:
        raise RuntimeError("requires the default CUDA queue")
    batch35 = exact35()
    result = {
        "device": torch.cuda.get_device_name(),
        "stream": {"current": current, "default": default},
        "budget": {
            "exact35_xsyev_ms": 65.3267,
            "target_total_ms": 50.0,
            "rounds_per_sweep": 15,
            "required_round_ms_5_sweeps": 50.0 / 75.0,
            "required_round_ms_6_sweeps": 50.0 / 90.0,
        },
        "batch4": evaluate(batch35[:4].contiguous(), "exact35_first4"),
        "batch35": evaluate(batch35, "exact35"),
        "submission_modified": False,
    }
    row = result["batch35"]["full_round_candidate"]
    numerical = result["batch35"]["numerical"]
    result["decision"] = (
        "continue to convergence test"
        if numerical["finite"]
        and numerical["relative_fro_vs_two_pass"] < 1.0e-4
        and row["projected_5_sweeps_ms"] < 50.0
        else "close: measured 5-6 sweep projection cannot beat 50 ms"
    )
    path = ROOT / "results" / "bw445_jacobi_fused_double128.json"
    path.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
