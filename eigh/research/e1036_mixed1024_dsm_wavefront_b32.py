"""E1036: DSM generation-table task wavefront for mixed1024 B32 chasing.

For sweep ``c`` and block ``b``, one task constructs a 32-entry Householder
and immediately applies it to the previous/current/next block window.  The
exact dependencies are

    (c,b) <- (c,b-1) and (c,b) <- (c-1,b+1).

Tasks with equal ``time = b + 3*c`` are independent.  The coefficient three
is necessary: ``b + 2*c`` still places the cross-tile predecessor
``(c-1,b+2)`` in the same level.  With coefficient three, equal-level task
order can be reversed without changing the FP64 reference result.  Four
cluster ranks own those tasks without replicating the reflector chain.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
from pathlib import Path
import statistics

import torch

import submission as sub
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
EXPECTED_HASH = "1b004468da94bcc117a448388f40af1017acb536b80117650313c7b7967b8e1c"
NAME = "e1036_band32_n1024_cluster4_dsm_wavefront"
OUTPUT = ROOT / "results/e1036_mixed1024_dsm_wavefront_b32_1b004468.json"
ORIGINAL = sub._e549_band32_to_tridiagonal_n1024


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

extern "C" __global__ __cluster_dims__(4, 1, 1)
__launch_bounds__(1024, 1)
void e1036_band32_n1024_cluster4_dsm_wavefront(
    float* __restrict__ matrices,
    float* __restrict__ reflectors) {
  constexpr int N = 1024;
  constexpr int B = 32;
  constexpr int MAX_BLOCKS = 32;
  constexpr int STORAGE = 64;
  constexpr int MAX_WINDOW = 3 * B;
  cg::cluster_group cluster = cg::this_cluster();
  const int rank = cluster.block_rank();
  const int matrix_id = blockIdx.x >> 2;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const long long matrix_base = (long long)matrix_id * N * N;
  const long long reflector_base =
      (long long)matrix_id * N * MAX_BLOCKS * STORAGE;

  __shared__ float vector[B];
  __shared__ float projection[MAX_WINDOW];
  __shared__ float scalar;
  __shared__ unsigned int local_ready[2][MAX_BLOCKS];

  if (rank == 0) {
    for (int item = tid; item < 2 * MAX_BLOCKS; item += blockDim.x)
      (&local_ready[0][0])[item] = 0u;
  }
  cluster.sync();
  unsigned int* ready = cluster.map_shared_rank(&local_ready[0][0], 0);

  // The final sweep is c=N-3, b=0, hence time=3*(N-3).
  #pragma unroll 1
  for (int time = 0; time <= 3 * (N - 3); ++time) {
    int task_index = 0;
    // time-b must be divisible by three.  Bounded b enumeration is only 32
    // integer tests, versus scanning all 1022 sweeps at every time level.
    for (int block = 0; block < MAX_BLOCKS; ++block) {
        const int delta = time - block;
        if (delta < 0 || delta % 3 != 0) continue;
        const int output_column = delta / 3;
        if (output_column < 0 || output_column >= N - 2) continue;
        const int remaining = N - output_column - 2;
        const int block_count = (remaining + B - 1) / B;
        if (block >= block_count) continue;

        const int index = task_index++;
        if ((index & 3) != rank) continue;

        const int support_start = output_column + 1 + block * B;
        const int length = min(B, N - support_start);
        const int source_column =
            block == 0 ? output_column : support_start - B;
        const int window_start = source_column;
        const int window_end = min(N, support_start + length + B);
        const int window = window_end - window_start;

        // Each task touches its previous/current/next block window.  Wait
        // only for the same-sweep chain predecessor and the previous-sweep
        // tasks whose windows overlap this one.  Every dependency has a
        // strictly smaller b+3*c level, so the clustered CTAs cannot form a
        // wait cycle even though they advance independently.
        if (tid == 0) {
          if (block > 0) {
            unsigned int* flag = ready
                + (output_column & 1) * MAX_BLOCKS + block - 1;
            while (atomicAdd(flag, 0u) < (unsigned int)(output_column + 1))
              __nanosleep(64);
          }
          if (output_column > 0) {
            const int previous_column = output_column - 1;
            const int previous_remaining = N - previous_column - 2;
            const int previous_blocks =
                (previous_remaining + B - 1) / B;
            // Waiting on block-2 is conservative for matrix ownership and
            // also guarantees that a parity slot is no longer observed by
            // any previous-generation consumer before c+2 reuses it.
            const int first_dependency = max(0, block - 2);
            const int last_dependency = min(previous_blocks - 1, block + 2);
            for (int dependency = first_dependency;
                 dependency <= last_dependency; ++dependency) {
              unsigned int* flag = ready
                  + (previous_column & 1) * MAX_BLOCKS + dependency;
              while (atomicAdd(flag, 0u)
                     < (unsigned int)(previous_column + 1))
                __nanosleep(64);
            }
          }
        }
        __syncthreads();

        // Generate a normalized reflector H=I-2vv^T that maps x to a
        // multiple of e0.  One warp preserves the production summation order.
        if (warp == 0) {
          float x = lane < length ? matrices[
              matrix_base + (long long)(support_start + lane) * N
              + source_column] : 0.0f;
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
          vector[lane] = x;
          const long long destination = reflector_base
              + ((long long)output_column * MAX_BLOCKS + block) * STORAGE;
          reflectors[destination + lane] = x;
        }
        __syncthreads();

        const int previous_width = support_start - window_start;
        const int next_start = support_start + length;
        const int next_width = window_end - next_start;

        // Previous cross tile: H*A_sp.  Compute one orientation and mirror
        // the result, rather than separately evaluating H*A and A*H.
        for (int local_column = warp; local_column < previous_width;
             local_column += 32) {
          float dot = lane < length
              ? vector[lane] * matrices[
                    matrix_base + (long long)(support_start + lane) * N
                    + window_start + local_column]
              : 0.0f;
          dot = warp_sum(dot);
          if (lane == 0) projection[local_column] = dot;
        }
        __syncthreads();
        for (int index2 = tid; index2 < length * previous_width;
             index2 += blockDim.x) {
          const int local_row = index2 / previous_width;
          const int local_column = index2 - local_row * previous_width;
          const long long position = matrix_base
              + (long long)(support_start + local_row) * N
              + window_start + local_column;
          const float updated = matrices[position]
              - 2.0f * vector[local_row] * projection[local_column];
          matrices[position] = updated;
          matrices[matrix_base
              + (long long)(window_start + local_column) * N
              + support_start + local_row] = updated;
        }
        __syncthreads();

        // Symmetric diagonal tile H*A_ss*H.  The rank-2 form needs one
        // matrix-vector product instead of two full left/right passes.
        for (int local_row = warp; local_row < length; local_row += 32) {
          float dot = lane < length
              ? matrices[matrix_base
                    + (long long)(support_start + local_row) * N
                    + support_start + lane] * vector[lane]
              : 0.0f;
          dot = warp_sum(dot);
          if (lane == 0) projection[local_row] = dot;
        }
        __syncthreads();
        if (warp == 0) {
          float dot = lane < length
              ? vector[lane] * projection[lane] : 0.0f;
          dot = warp_sum(dot);
          if (lane == 0) scalar = dot;
        }
        __syncthreads();
        const float diagonal_scalar = scalar;
        for (int index2 = tid; index2 < length * length;
             index2 += blockDim.x) {
          const int local_row = index2 / length;
          const int local_column = index2 - local_row * length;
          const float w_row = 2.0f * (
              projection[local_row]
              - vector[local_row] * diagonal_scalar);
          const float w_column = 2.0f * (
              projection[local_column]
              - vector[local_column] * diagonal_scalar);
          matrices[matrix_base
              + (long long)(support_start + local_row) * N
              + support_start + local_column]
              -= w_row * vector[local_column]
              + vector[local_row] * w_column;
        }
        __syncthreads();

        // Next cross tile: H*A_sn, again mirrored after one projection.
        for (int local_column = warp; local_column < next_width;
             local_column += 32) {
          float dot = lane < length
              ? vector[lane] * matrices[
                    matrix_base + (long long)(support_start + lane) * N
                    + next_start + local_column]
              : 0.0f;
          dot = warp_sum(dot);
          if (lane == 0) projection[local_column] = dot;
        }
        __syncthreads();
        for (int index2 = tid; index2 < length * next_width;
             index2 += blockDim.x) {
          const int local_row = index2 / next_width;
          const int local_column = index2 - local_row * next_width;
          const long long position = matrix_base
              + (long long)(support_start + local_row) * N
              + next_start + local_column;
          const float updated = matrices[position]
              - 2.0f * vector[local_row] * projection[local_column];
          matrices[position] = updated;
          matrices[matrix_base
              + (long long)(next_start + local_column) * N
              + support_start + local_row] = updated;
        }
        __syncthreads();

        if (tid == 0) {
          __threadfence();
          atomicExch(
              ready
                  + (output_column & 1) * MAX_BLOCKS + block,
              (unsigned int)(output_column + 1));
        }
        __syncthreads();
    }
  }
}
'''


def source_hash() -> str:
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


@sub.memo(maxsize=1)
def kernel():
    return sub.CUDAKernel(sub._fast_nvrtc_compile(SOURCE, NAME), NAME)


@torch.no_grad()
def chase(matrix: torch.Tensor):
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


def exact_mask(data: torch.Tensor):
    _, repeated, _, stats = sub._e094_fused_n1024_route(data)
    dynamic = stats[:, 3] / stats[:, 2].clamp_min(1.0e-30)
    ratio = stats[:, 0] / stats[:, 1].clamp_min(1.0e-30).sqrt()
    dense = (dynamic > 1.0e3) & (dynamic < 1.0e6) & (ratio.abs() < 0.5)
    clustered = (dynamic < 1.01) & (ratio > 1.0) & ~repeated
    repeated = repeated & ~(dense | clustered)
    return ~(dense | repeated | clustered)


@torch.no_grad()
def common_band(matrix: torch.Tensor):
    exact = matrix[exact_mask(matrix)].contiguous()
    native = sub._e549_native_band32_mask(exact)
    reduced, _ = sub.dense_to_band32(
        exact[~native].contiguous(), precision="tf32", save_panels=False
    )
    return torch.cat((reduced, exact[native].contiguous()), dim=0)


def matrix_for(rotation=None):
    declared = 770002 if rotation is None else _combine(770002, rotation)
    return generate_input(
        60, 1024, 2, benchmark_input_seed(declared), "mixed"
    )


@contextlib.contextmanager
def patched(candidate: bool):
    sub._e549_band32_to_tridiagonal_n1024 = chase if candidate else ORIGINAL
    try:
        yield
    finally:
        sub._e549_band32_to_tridiagonal_n1024 = ORIGINAL


@torch.no_grad()
def parent(matrix: torch.Tensor, candidate: bool):
    with patched(candidate):
        return sub.custom_kernel(matrix)


def elapsed(function):
    clear_l2_cache()
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    begin.record()
    output = function()
    end.record()
    end.synchronize()
    value = float(begin.elapsed_time(end))
    del output
    return value


def paired(base, candidate, pairs=16):
    base(); candidate(); candidate(); base(); torch.cuda.synchronize()
    a, b, savings = [], [], []
    for index in range(pairs):
        if index & 1:
            new = elapsed(candidate); old = elapsed(base)
        else:
            old = elapsed(base); new = elapsed(candidate)
        a.append(old); b.append(new); savings.append(old - new)
    return {
        "base_median_ms": statistics.median(a),
        "candidate_median_ms": statistics.median(b),
        "paired_saving_median_ms": statistics.median(savings),
        "wins": sum(value > 0.0 for value in savings),
        "pairs": pairs,
        "base_samples_ms": a,
        "candidate_samples_ms": b,
        "paired_savings_ms": savings,
    }


@torch.no_grad()
def main():
    observed = source_hash()
    if observed != EXPECTED_HASH:
        raise RuntimeError(f"source drift: {observed}")
    matrix = matrix_for()
    band = common_band(matrix)
    baseline_stage = ORIGINAL(band)
    candidate_stage = chase(band)
    tri_difference = float(
        (baseline_stage[0] - candidate_stage[0]).abs().amax()
    )
    indices = torch.arange(1024, device=band.device)
    outside = (indices[:, None] - indices[None, :]).abs() > 1
    off_tridiagonal = float(candidate_stage[0][:, outside].abs().amax())
    production_off_tridiagonal = float(
        baseline_stage[0][:, outside].abs().amax()
    )
    diagonal_difference = float((
        baseline_stage[0].diagonal(dim1=-2, dim2=-1)
        - candidate_stage[0].diagonal(dim1=-2, dim2=-1)
    ).abs().amax())
    subdiagonal_difference = float((
        torch.diagonal(baseline_stage[0], offset=-1, dim1=-2, dim2=-1)
        - torch.diagonal(candidate_stage[0], offset=-1, dim1=-2, dim2=-1)
    ).abs().amax())

    candidate_output = parent(matrix, True)
    checker = list(check_implementation(matrix, candidate_output))
    result = {
        "experiment": "E1036 mixed1024 exact B32 DSM task wavefront",
        "submission_sha256": observed,
        "batch": int(band.shape[0]),
        "stage_diagnostics": {
            "max_difference_from_production": tri_difference,
            "max_off_tridiagonal": off_tridiagonal,
            "production_max_off_tridiagonal": production_off_tridiagonal,
            "diagonal_difference": diagonal_difference,
            "subdiagonal_difference": subdiagonal_difference,
        },
        "checker": checker,
        "stage_timing": None,
        "parent_timing": None,
        "decision": "CORRECTNESS_GATE",
    }
    if checker[0]:
        result["stage_timing"] = paired(
            lambda: ORIGINAL(band), lambda: chase(band), pairs=16
        )
        if result["stage_timing"]["paired_saving_median_ms"] >= 2.0:
            result["parent_timing"] = paired(
                lambda: parent(matrix, False),
                lambda: parent(matrix, True),
                pairs=12,
            )
            result["decision"] = "PERFORMANCE_GATE"
        else:
            result["decision"] = "NO_GO_STAGE"
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
