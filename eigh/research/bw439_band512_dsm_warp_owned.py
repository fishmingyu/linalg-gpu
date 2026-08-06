"""B200 DSM + warp-owned n512 B32 bulge chase.

Production redundantly constructs the reflector chain in all eight CTAs and
uses eight- or sixteen-warp CTA groups for each independent tile.  This
candidate lets rank zero construct the chain once, exposes it to the cluster
through distributed shared memory, and assigns one complete tile to each of
two warps per CTA.  The exact column DAG then needs only two cluster barriers.

Research only: the script patches ``submission.py`` in-process for parent A/B
and never edits the submission.
"""

from __future__ import annotations

import argparse
import functools
import json
from pathlib import Path

import torch

import submission as sub
from reference import generate_input
from research import bw411_band512_cluster16 as common
from research.benchmark_inputs import benchmark_input_seed


ROOT = Path(__file__).resolve().parents[1]
NAME = "bw439_band512_dsm_warp_owned"
CLUSTER = 8
THREADS = 64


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

extern "C" __global__ __cluster_dims__(8, 1, 1) __launch_bounds__(64, 8)
void bw439_band512_dsm_warp_owned(
    float* __restrict__ matrices,
    float* __restrict__ reflectors) {
  constexpr int N = 512;
  constexpr int B = 32;
  constexpr int MAX_BLOCKS = 16;
  constexpr int STORAGE = 64;
  cg::cluster_group cluster = cg::this_cluster();
  const int rank = cluster.block_rank();
  const int matrix_id = blockIdx.x >> 3;
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const long long matrix_base = (long long)matrix_id * N * N;
  const long long reflector_base =
      (long long)matrix_id * N * MAX_BLOCKS * STORAGE;

  // Only rank zero populates this array.  map_shared_rank makes the same
  // address readable by the seven direct-owner CTAs after cluster.sync().
  __shared__ float local_vectors[MAX_BLOCKS][B];
  float* vectors = cluster.map_shared_rank(&local_vectors[0][0], 0);

  for (int column = 0; column < N - 2; ++column) {
    const int remaining = N - column - 2;
    const int block_count = (remaining + B - 1) / B;
    const int first = column + 1;

    if (rank == 0 && warp == 0) {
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
      local_vectors[0][lane] = x;
      reflectors[reflector_base
          + ((long long)column * MAX_BLOCKS) * STORAGE + lane] = x;

      // The chain is lane-distributed in registers.  A shuffle replaces the
      // shared projection/barrier pair used by the multi-warp implementation.
      float previous_v = x;
      #pragma unroll 1
      for (int block = 1; block < block_count; ++block) {
        const int previous = first + (block - 1) * B;
        const int support = previous + B;
        const int length = min(B, N - support);
        const float previous_v0 = __shfl_sync(
            0xffffffffu, previous_v, 0);
        float next_x = 0.0f;
        if (lane < length) {
          #pragma unroll
          for (int j = 0; j < B; ++j) {
            const float vj = __shfl_sync(0xffffffffu, previous_v, j);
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
        local_vectors[block][lane] = next_x;
        reflectors[reflector_base
            + ((long long)column * MAX_BLOCKS + block) * STORAGE + lane]
            = next_x;
        previous_v = next_x;
      }

      // Transform the structurally nonzero prefix row/column with H_0.
      float prefix = lane < first_length
          ? matrices[matrix_base + (long long)column * N + first + lane]
              * local_vectors[0][lane]
          : 0.0f;
      prefix = warp_sum(prefix);
      prefix = __shfl_sync(0xffffffffu, prefix, 0);
      if (lane < first_length) {
        const float updated = matrices[
            matrix_base + (long long)column * N + first + lane]
            - 2.0f * prefix * local_vectors[0][lane];
        matrices[matrix_base + (long long)column * N + first + lane]
            = updated;
        matrices[matrix_base + (long long)(first + lane) * N + column]
            = updated;
      }
    }
    cluster.sync();

    // Two direct-owner warps cover blocks rank and rank+8.  Every quantity
    // needed for a tile stays lane-distributed; no CTA barrier is required.
    const int block = rank + warp * 8;
    if (block < block_count) {
      const int support = first + block * B;
      const int length = min(B, N - support);
      const float vr = lane < length ? vectors[block * B + lane] : 0.0f;

      float row_dot = 0.0f;
      if (lane < length) {
        #pragma unroll
        for (int j = 0; j < B; ++j) {
          if (j < length) {
            row_dot = fmaf(
                matrices[matrix_base + (long long)(support + lane) * N
                    + support + j],
                vectors[block * B + j], row_dot);
          }
        }
      }
      float center = warp_sum(vr * row_dot);
      center = __shfl_sync(0xffffffffu, center, 0);
      const float wr = 2.0f * (row_dot - vr * center);
      if (lane < length) {
        #pragma unroll
        for (int j = 0; j < B; ++j) {
          if (j < length) {
            const float wj = 2.0f * (
                __shfl_sync(0xffffffffu, row_dot, j)
                - vectors[block * B + j] * center);
            matrices[matrix_base + (long long)(support + lane) * N
                + support + j] -= wr * vectors[block * B + j] + vr * wj;
          }
        }
      }

      if (block + 1 < block_count) {
        const int next = support + B;
        const int next_length = min(B, N - next);
        float right_dot = 0.0f;
        if (lane < length) {
          #pragma unroll
          for (int j = 0; j < B; ++j) {
            if (j < next_length) {
              right_dot = fmaf(
                  matrices[matrix_base + (long long)(support + lane) * N
                      + next + j],
                  vectors[(block + 1) * B + j], right_dot);
            }
          }
        }
        float left_dot = 0.0f;
        if (lane < next_length) {
          #pragma unroll
          for (int j = 0; j < B; ++j) {
            if (j < length) {
              left_dot = fmaf(
                  matrices[matrix_base + (long long)(next + lane) * N
                      + support + j],
                  vectors[block * B + j], left_dot);
            }
          }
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
                  - 2.0f * right_dot * vectors[(block + 1) * B + j]
                  + 4.0f * vr * cross * vectors[(block + 1) * B + j];
              matrices[matrix_base + (long long)(support + lane) * N
                  + next + j] = updated;
              matrices[matrix_base + (long long)(next + j) * N
                  + support + lane] = updated;
            }
          }
        }
      } else {
        // The block-count convention excludes a trailing scalar when the
        // active range is an exact multiple of B.  It is an identity block,
        // but its cross row still receives the left H action.
        const int tail = support + length;
        if (tail < N) {
          float tail_dot = lane < length
              ? matrices[matrix_base + (long long)tail * N + support + lane]
                  * vr
              : 0.0f;
          tail_dot = warp_sum(tail_dot);
          tail_dot = __shfl_sync(0xffffffffu, tail_dot, 0);
          if (lane < length) {
            const float updated = matrices[
                matrix_base + (long long)tail * N + support + lane]
                - 2.0f * tail_dot * vr;
            matrices[matrix_base + (long long)tail * N + support + lane]
                = updated;
            matrices[matrix_base + (long long)(support + lane) * N + tail]
                = updated;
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
        (matrix.shape[0], 512, 16, 64),
        device=matrix.device,
        dtype=torch.float32,
    )
    kernel().launch(
        (matrix.shape[0] * CLUSTER, 1, 1),
        (THREADS, 1, 1),
        (output, reflectors),
    )
    return output, reflectors


def evaluate(pairs: int, parent_pairs: int) -> dict[str, object]:
    mixed = generate_input(
        640, 512, 2, benchmark_input_seed(770001), "mixed"
    )
    band = mixed[sub.mixed_profile_masks(mixed)["band"]].contiguous()
    dense2048 = generate_input(
        8, 2048, 1, benchmark_input_seed(224466), "dense"
    )
    reference = sub._e214_band32_to_tridiagonal_n512(band)
    candidate = reduce(band)
    torch.cuda.synchronize()
    numerical = common.numerical_comparison(
        reference, candidate, common.active_reflector_vectors()
    )
    result: dict[str, object] = {
        "device": torch.cuda.get_device_name(),
        "actual_mixed_seed": benchmark_input_seed(770001),
        "batch": int(band.shape[0]),
        "geometry": {
            "cluster": CLUSTER,
            "threads_per_cta": THREADS,
            "warps_per_cta": THREADS // 32,
            "grid_ctas": int(band.shape[0]) * CLUSTER,
            "reflector_chain_owners": 1,
            "column_cluster_barriers": 2,
            "transport": "distributed shared memory",
        },
        "numerical": numerical,
    }
    print("numerical", numerical, flush=True)
    numerically_valid = (
        bool(numerical["finite"])
        and float(numerical["tri_max_abs"]) <= 1.0e-5
        and float(numerical["reflector_sign_aligned_max_abs"]) <= 1.0e-4
    )
    if not numerically_valid:
        result["decision"] = "kill: numerical mismatch"
        return result

    correctness = common.parent_correctness(mixed, dense2048, reduce)
    result["parent_correctness"] = correctness
    print("parent correctness", correctness, flush=True)
    if not all(bool(row.get("correct", False)) for row in correctness.values()):
        result["decision"] = "kill: parent correctness"
        return result

    isolated = common.paired_benchmark(
        lambda: sub._e214_band32_to_tridiagonal_n512(band),
        lambda: reduce(band),
        pairs,
    )
    result["isolated"] = isolated
    print("isolated", isolated, flush=True)
    if float(isolated["speedup"]) < 1.03:
        result["decision"] = "kill: isolated speedup below 3%"
        return result

    result["parents"] = {
        "mixed512": common.paired_benchmark(
            lambda: common.parent_call(mixed),
            lambda: common.parent_call(mixed, reduce),
            parent_pairs,
        ),
        "dense2048": common.paired_benchmark(
            lambda: common.parent_call(dense2048),
            lambda: common.parent_call(dense2048, reduce),
            parent_pairs,
        ),
    }
    result["decision"] = "parent A/B complete"
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pairs", type=int, default=20)
    parser.add_argument("--parent-pairs", type=int, default=12)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "results" / "bw439_band512_dsm_warp_owned.json",
    )
    args = parser.parse_args()
    result = evaluate(args.pairs, args.parent_pairs)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {args.output}", flush=True)


if __name__ == "__main__":
    main()
