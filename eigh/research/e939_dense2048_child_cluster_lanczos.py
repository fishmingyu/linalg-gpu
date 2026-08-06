"""E939: cluster4 DSM two-probe Lanczos3 for dense2048 n1024 children."""

from __future__ import annotations

from contextlib import contextmanager
from functools import cache
import hashlib
import json
from pathlib import Path
import statistics
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import submission as sub
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


EXPECTED_HASH = "15afe4dadd11305f1b8de0279bc45fa83338b59159319a7d557ebf5049ebb14e"
ORIGINAL = sub.stochastic_lanczos_stats
ROTATIONS = (1, 2, 3, 17, 42, 123, 999, 1729, 5907, 65537, 99173, 314159, 675891, 20260703, 8675309)
NAME = "e939_n1024_cluster4_two_probe_lanczos3"
SOURCE = r'''
#include <cuda_runtime.h>
#include <cooperative_groups.h>
namespace cg = cooperative_groups;

static __device__ __forceinline__ float e939_warp_sum(float value) {
  value += __shfl_down_sync(0xffffffffu, value, 16);
  value += __shfl_down_sync(0xffffffffu, value, 8);
  value += __shfl_down_sync(0xffffffffu, value, 4);
  value += __shfl_down_sync(0xffffffffu, value, 2);
  value += __shfl_down_sync(0xffffffffu, value, 1);
  return value;
}

extern "C" __global__
__cluster_dims__(4, 1, 1)
__launch_bounds__(256, 1)
void e939_n1024_cluster4_two_probe_lanczos3(
    const float* __restrict__ matrix,
    float* __restrict__ diagonal_out,
    float* __restrict__ off_out) {
  constexpr int N = 1024;
  constexpr int CLUSTER = 4;
  constexpr int SLICE = N / CLUSTER;
  constexpr int WARPS = 8;
  cg::cluster_group cluster = cg::this_cluster();
  const int rank = cluster.block_rank();
  const int batch = blockIdx.x / CLUSTER;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const long long matrix_base = (long long)batch * N * N;

  __shared__ float previous[2][SLICE];
  __shared__ float current[2][SLICE];
  __shared__ float product[2][SLICE];
  __shared__ float warp_partial[2][WARPS];
  __shared__ float cta_reduction[2];
  __shared__ float root_scalar[2];
  __shared__ float root_diagonal[2][3];
  __shared__ float root_off[2][2];

  const int global_index = rank * SLICE + tid;
  previous[0][tid] = 0.0f;
  previous[1][tid] = 0.0f;
  current[0][tid] = 0.03125f;
  current[1][tid] = (global_index & 1) ? -0.03125f : 0.03125f;
  cluster.sync();
  float beta0 = 0.0f;
  float beta1 = 0.0f;

  #pragma unroll
  for (int step = 0; step < 3; ++step) {
    for (int local_row = warp; local_row < SLICE; local_row += WARPS) {
      const int row = rank * SLICE + local_row;
      float value0 = 0.0f;
      float value1 = 0.0f;
      #pragma unroll
      for (int source_rank = 0; source_rank < CLUSTER; ++source_rank) {
        float* remote0 = cluster.map_shared_rank(current[0], source_rank);
        float* remote1 = cluster.map_shared_rank(current[1], source_rank);
        const int column_base = source_rank * SLICE;
        for (int local_column = lane; local_column < SLICE; local_column += 32) {
          const float a = matrix[
              matrix_base + (long long)row * N + column_base + local_column];
          value0 = fmaf(a, remote0[local_column], value0);
          value1 = fmaf(a, remote1[local_column], value1);
        }
      }
      value0 = e939_warp_sum(value0);
      value1 = e939_warp_sum(value1);
      if (lane == 0) {
        product[0][local_row] = value0 - beta0 * previous[0][local_row];
        product[1][local_row] = value1 - beta1 * previous[1][local_row];
      }
    }
    __syncthreads();

    #pragma unroll
    for (int probe = 0; probe < 2; ++probe) {
      float partial = current[probe][tid] * product[probe][tid];
      partial = e939_warp_sum(partial);
      if (lane == 0) warp_partial[probe][warp] = partial;
      __syncthreads();
      if (warp == 0) {
        float value = lane < WARPS ? warp_partial[probe][lane] : 0.0f;
        value = e939_warp_sum(value);
        if (lane == 0) cta_reduction[probe] = value;
      }
      __syncthreads();
    }
    cluster.sync();
    if (rank == 0 && tid < 2) {
      const int probe = tid;
      float value = 0.0f;
      #pragma unroll
      for (int source_rank = 0; source_rank < CLUSTER; ++source_rank)
        value += cluster.map_shared_rank(cta_reduction, source_rank)[probe];
      root_scalar[probe] = value;
      root_diagonal[probe][step] = value;
    }
    cluster.sync();
    const float alpha0 = cluster.map_shared_rank(root_scalar, 0)[0];
    const float alpha1 = cluster.map_shared_rank(root_scalar, 0)[1];

    const float residual0 = product[0][tid] - alpha0 * current[0][tid];
    const float residual1 = product[1][tid] - alpha1 * current[1][tid];
    product[0][tid] = residual0;
    product[1][tid] = residual1;
    float norm0 = e939_warp_sum(residual0 * residual0);
    float norm1 = e939_warp_sum(residual1 * residual1);
    if (lane == 0) {
      warp_partial[0][warp] = norm0;
      warp_partial[1][warp] = norm1;
    }
    __syncthreads();
    if (warp == 0) {
      float value0 = lane < WARPS ? warp_partial[0][lane] : 0.0f;
      float value1 = lane < WARPS ? warp_partial[1][lane] : 0.0f;
      value0 = e939_warp_sum(value0);
      value1 = e939_warp_sum(value1);
      if (lane == 0) {
        cta_reduction[0] = value0;
        cta_reduction[1] = value1;
      }
    }
    cluster.sync();
    if (rank == 0 && tid < 2) {
      const int probe = tid;
      float value = 0.0f;
      #pragma unroll
      for (int source_rank = 0; source_rank < CLUSTER; ++source_rank)
        value += cluster.map_shared_rank(cta_reduction, source_rank)[probe];
      value = sqrtf(fmaxf(value, 1.0e-40f));
      root_scalar[probe] = value;
      if (step < 2) root_off[probe][step] = value;
    }
    cluster.sync();
    const float next_beta0 = cluster.map_shared_rank(root_scalar, 0)[0];
    const float next_beta1 = cluster.map_shared_rank(root_scalar, 0)[1];
    previous[0][tid] = current[0][tid];
    previous[1][tid] = current[1][tid];
    current[0][tid] = residual0 / next_beta0;
    current[1][tid] = residual1 / next_beta1;
    beta0 = next_beta0;
    beta1 = next_beta1;
    cluster.sync();
  }

  if (rank == 0 && tid < 6) {
    const int probe = tid / 3;
    const int index = tid - probe * 3;
    diagonal_out[(batch * 2 + probe) * 3 + index] = root_diagonal[probe][index];
  }
  if (rank == 0 && tid < 4) {
    const int probe = tid / 2;
    const int index = tid - probe * 2;
    off_out[(batch * 2 + probe) * 2 + index] = root_off[probe][index];
  }
}
'''


@cache
def kernel():
    return sub.CUDAKernel(sub._fast_nvrtc_compile(SOURCE, NAME), NAME)


@torch.no_grad()
def cluster_stats(matrix: torch.Tensor, *, steps: int = 3, probes: int = 2):
    if matrix.shape[-1] != 1024 or steps != 3 or probes != 2:
        return ORIGINAL(matrix, steps=steps, probes=probes)
    batch = matrix.shape[0]
    diagonal = torch.empty((batch * 2, 3), device=matrix.device)
    off_diagonal = torch.empty((batch * 2, 2), device=matrix.device)
    kernel().launch(
        (batch * 4, 1, 1),
        (256, 1, 1),
        (matrix, diagonal, off_diagonal),
    )
    tridiagonal = (
        torch.diag_embed(diagonal)
        + torch.diag_embed(off_diagonal, offset=1)
        + torch.diag_embed(off_diagonal, offset=-1)
    )
    nodes, vectors = torch.linalg.eigh(tridiagonal)
    nodes = nodes.reshape(batch, 2, 3)
    weights = vectors[:, 0, :].square().reshape(batch, 2, 3)
    sorted_nodes, order = nodes.reshape(batch, 6).sort(dim=-1)
    sorted_weights = weights.reshape(batch, 6).gather(1, order) * 0.5
    median_index = (sorted_weights.cumsum(dim=-1) < 0.5).sum(dim=-1)
    median_index.clamp_max_(5)
    median = sorted_nodes.gather(1, median_index[:, None])[:, 0]
    return median, sorted_nodes[:, 0], sorted_nodes[:, -1]


@contextmanager
def patched(candidate: bool):
    sub.stochastic_lanczos_stats = cluster_stats if candidate else ORIGINAL
    try:
        yield
    finally:
        sub.stochastic_lanczos_stats = ORIGINAL


def parent(data, candidate):
    with patched(candidate):
        return sub.custom_kernel(data)


def elapsed(function):
    clear_l2_cache()
    begin, end = torch.cuda.Event(True), torch.cuda.Event(True)
    begin.record()
    output = function()
    end.record()
    end.synchronize()
    value = float(begin.elapsed_time(end))
    del output
    return value


def paired(functions, pairs=24):
    names = tuple(functions)
    samples = {name: [] for name in names}
    savings = []
    for pair in range(pairs):
        order = names if pair % 2 == 0 else tuple(reversed(names))
        local = {}
        for name in order:
            local[name] = elapsed(functions[name])
            samples[name].append(local[name])
        savings.append(local[names[0]] - local[names[1]])
    return {
        "median_ms": {
            name: statistics.median(values) for name, values in samples.items()
        },
        "samples_ms": samples,
        "paired_savings_ms": savings,
        "median_paired_saving_ms": statistics.median(savings),
        "candidate_wins": sum(value > 0.0 for value in savings),
    }


@torch.no_grad()
def main():
    digest = hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()
    if digest != EXPECTED_HASH:
        raise RuntimeError(f"source drift: {digest}")
    actual = generate_input(
        8, 2048, 1, benchmark_input_seed(224466), "dense"
    )
    captured = []

    def capture(matrix, **kwargs):
        if matrix.shape[-1] == 1024 and not captured:
            captured.append(matrix.detach().clone())
        return ORIGINAL(matrix, **kwargs)

    sub.stochastic_lanczos_stats = capture
    try:
        sub.custom_kernel(actual)
        torch.cuda.synchronize()
    finally:
        sub.stochastic_lanczos_stats = ORIGINAL
    child = captured[0]
    baseline_stats = ORIGINAL(child, steps=3, probes=2)
    candidate_stats = cluster_stats(child)
    torch.cuda.synchronize()
    stats_delta = {
        name: float((candidate_stats[index] - baseline_stats[index]).abs().max())
        for index, name in enumerate(("median", "lower", "upper"))
    }

    checks = []
    for rotation in (None, *ROTATIONS):
        declared = 224466 if rotation is None else _combine(224466, rotation)
        data = generate_input(
            8, 2048, 1, benchmark_input_seed(declared), "dense"
        )
        output = parent(data, True)
        torch.cuda.synchronize()
        checks.append(
            {
                "rotation": rotation,
                "checker": list(check_implementation(data, output)),
            }
        )
        if not checks[-1]["checker"][0]:
            break

    ORIGINAL(child, steps=3, probes=2)
    cluster_stats(child)
    parent(actual, False)
    parent(actual, True)
    torch.cuda.synchronize()
    isolated = paired(
        {
            "baseline": lambda: ORIGINAL(child, steps=3, probes=2),
            "candidate": lambda: cluster_stats(child),
        }
    )
    parent_timing = paired(
        {
            "baseline": lambda: parent(actual, False),
            "candidate": lambda: parent(actual, True),
        }
    )
    result = {
        "experiment": "E939 dense2048 child cluster4 two-probe Lanczos3",
        "submission_sha256": digest,
        "stats_max_abs_delta": stats_delta,
        "checks": checks,
        "all_safe": len(checks) == len(ROTATIONS) + 1 and all(
            row["checker"][0] for row in checks
        ),
        "isolated_timing": isolated,
        "parent_timing": parent_timing,
    }
    path = ROOT / f"results/e939_dense2048_child_cluster_lanczos_{digest[:8]}.json"
    path.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
