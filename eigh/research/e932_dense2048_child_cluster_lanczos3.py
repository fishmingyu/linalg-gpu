"""E932: cluster4 joint two-probe Lanczos3 for dense2048 n1024 children.

The generic child estimator needs both Walsh probes.  Four CTAs split the
1024 rows, load each matrix element once per step, and advance both recurrences
in DSM.  This keeps the robust two-probe mathematics while fixing the low
occupancy that made E926's one-CTA joint implementation neutral.
"""

from __future__ import annotations

from contextlib import contextmanager
from eval import _combine
import functools
import hashlib
import json
from pathlib import Path
import statistics
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


EXPECTED_HASH = "15afe4dadd11305f1b8de0279bc45fa83338b59159319a7d557ebf5049ebb14e"
OUTPUT = ROOT / "results/e932_dense2048_child_cluster_lanczos3_15afe4da.json"
ROTATIONS = (None, 17, 5907, 99173, 20260703, 314159, 675891)
ORIGINAL_SPLIT = sub.spectral_split_eigh_2048
ORIGINAL_STATS = sub.stochastic_lanczos_stats
NAME = "e932_n1024_cluster4_joint_lanczos3"


SOURCE = r'''
#include <cuda_runtime.h>
#include <cooperative_groups.h>
namespace cg = cooperative_groups;

static __device__ __forceinline__ float e932_warp_sum(float value) {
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
void e932_n1024_cluster4_joint_lanczos3(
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
  const int row = rank * SLICE + tid;
  const long long matrix_base = (long long)batch * N * N;

  __shared__ float previous[2][SLICE];
  __shared__ float current[2][SLICE];
  __shared__ float product[2][SLICE];
  __shared__ float warp_partial[2][WARPS];
  __shared__ float cta_reduction[2];
  __shared__ float root_scalar[2];
  __shared__ float root_diagonal[2][3];
  __shared__ float root_off[2][2];

  previous[0][tid] = 0.0f;
  previous[1][tid] = 0.0f;
  current[0][tid] = 0.03125f;
  current[1][tid] = (row & 1) ? -0.03125f : 0.03125f;
  cluster.sync();
  float beta0 = 0.0f;
  float beta1 = 0.0f;

  #pragma unroll
  for (int step = 0; step < 3; ++step) {
    for (int local_row = warp; local_row < SLICE; local_row += WARPS) {
      const int global_row = rank * SLICE + local_row;
      float value0 = 0.0f;
      float value1 = 0.0f;
      #pragma unroll
      for (int source_rank = 0; source_rank < CLUSTER; ++source_rank) {
        float* remote0 = cluster.map_shared_rank(current[0], source_rank);
        float* remote1 = cluster.map_shared_rank(current[1], source_rank);
        const int column_base = source_rank * SLICE;
        for (int local_column = lane; local_column < SLICE; local_column += 32) {
          const float a = matrix[
              matrix_base + (long long)global_row * N
              + column_base + local_column];
          value0 = fmaf(a, remote0[local_column], value0);
          value1 = fmaf(a, remote1[local_column], value1);
        }
      }
      value0 = e932_warp_sum(value0);
      value1 = e932_warp_sum(value1);
      if (lane == 0) {
        product[0][local_row] = value0 - beta0 * previous[0][local_row];
        product[1][local_row] = value1 - beta1 * previous[1][local_row];
      }
    }
    __syncthreads();

    float partial0 = e932_warp_sum(current[0][tid] * product[0][tid]);
    float partial1 = e932_warp_sum(current[1][tid] * product[1][tid]);
    if (lane == 0) {
      warp_partial[0][warp] = partial0;
      warp_partial[1][warp] = partial1;
    }
    __syncthreads();
    if (warp == 0) {
      partial0 = e932_warp_sum(lane < WARPS ? warp_partial[0][lane] : 0.0f);
      partial1 = e932_warp_sum(lane < WARPS ? warp_partial[1][lane] : 0.0f);
      if (lane == 0) {
        cta_reduction[0] = partial0;
        cta_reduction[1] = partial1;
      }
    }
    cluster.sync();
    if (rank == 0 && tid == 0) {
      float value0 = 0.0f;
      float value1 = 0.0f;
      #pragma unroll
      for (int source_rank = 0; source_rank < CLUSTER; ++source_rank) {
        float* remote = cluster.map_shared_rank(cta_reduction, source_rank);
        value0 += remote[0];
        value1 += remote[1];
      }
      root_scalar[0] = value0;
      root_scalar[1] = value1;
      root_diagonal[0][step] = value0;
      root_diagonal[1][step] = value1;
    }
    cluster.sync();
    float* scalar0 = cluster.map_shared_rank(root_scalar, 0);
    const float alpha0 = scalar0[0];
    const float alpha1 = scalar0[1];

    const float residual0 = product[0][tid] - alpha0 * current[0][tid];
    const float residual1 = product[1][tid] - alpha1 * current[1][tid];
    product[0][tid] = residual0;
    product[1][tid] = residual1;
    partial0 = e932_warp_sum(residual0 * residual0);
    partial1 = e932_warp_sum(residual1 * residual1);
    if (lane == 0) {
      warp_partial[0][warp] = partial0;
      warp_partial[1][warp] = partial1;
    }
    __syncthreads();
    if (warp == 0) {
      partial0 = e932_warp_sum(lane < WARPS ? warp_partial[0][lane] : 0.0f);
      partial1 = e932_warp_sum(lane < WARPS ? warp_partial[1][lane] : 0.0f);
      if (lane == 0) {
        cta_reduction[0] = partial0;
        cta_reduction[1] = partial1;
      }
    }
    cluster.sync();
    if (rank == 0 && tid == 0) {
      float value0 = 0.0f;
      float value1 = 0.0f;
      #pragma unroll
      for (int source_rank = 0; source_rank < CLUSTER; ++source_rank) {
        float* remote = cluster.map_shared_rank(cta_reduction, source_rank);
        value0 += remote[0];
        value1 += remote[1];
      }
      value0 = sqrtf(fmaxf(value0, 1.0e-40f));
      value1 = sqrtf(fmaxf(value1, 1.0e-40f));
      root_scalar[0] = value0;
      root_scalar[1] = value1;
      if (step < 2) {
        root_off[0][step] = value0;
        root_off[1][step] = value1;
      }
    }
    cluster.sync();
    scalar0 = cluster.map_shared_rank(root_scalar, 0);
    const float next_beta0 = scalar0[0];
    const float next_beta1 = scalar0[1];
    previous[0][tid] = current[0][tid];
    previous[1][tid] = current[1][tid];
    current[0][tid] = residual0 / next_beta0;
    current[1][tid] = residual1 / next_beta1;
    beta0 = next_beta0;
    beta1 = next_beta1;
    cluster.sync();
  }

  if (rank == 0) {
    if (tid < 6) {
      const int probe = tid / 3;
      const int index = tid - probe * 3;
      diagonal_out[(batch * 2 + probe) * 3 + index]
          = root_diagonal[probe][index];
    }
    if (tid < 4) {
      const int probe = tid / 2;
      const int index = tid - probe * 2;
      off_out[(batch * 2 + probe) * 2 + index]
          = root_off[probe][index];
    }
  }
}
'''


@functools.cache
def kernel():
    return sub.CUDAKernel(sub._fast_nvrtc_compile(SOURCE, NAME), NAME)


@torch.no_grad()
def cluster_stats(matrix: torch.Tensor, *, steps: int = 3, probes: int = 2):
    if matrix.shape[-1] != 1024 or steps != 3 or probes != 2:
        return ORIGINAL_STATS(matrix, steps=steps, probes=probes)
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


def candidate_split(data: torch.Tensor, **kwargs):
    kwargs["child_lanczos_stats_fn"] = cluster_stats
    return ORIGINAL_SPLIT(data, **kwargs)


@contextmanager
def patched(candidate: bool):
    sub.spectral_split_eigh_2048 = candidate_split if candidate else ORIGINAL_SPLIT
    try:
        yield
    finally:
        sub.spectral_split_eigh_2048 = ORIGINAL_SPLIT


def matrix_for(rotation: int | None = None) -> torch.Tensor:
    declared = 224466 if rotation is None else _combine(224466, rotation)
    return generate_input(8, 2048, 1, benchmark_input_seed(declared), "dense")


@torch.no_grad()
def solve(data: torch.Tensor, candidate: bool):
    with patched(candidate):
        return sub.custom_kernel(data)


@torch.no_grad()
def validate(data: torch.Tensor, candidate: bool) -> dict:
    original = torch.linalg.eigh
    calls: list[list[int]] = []

    def wrapper(matrix, *args, **kwargs):
        if matrix.shape[-1] >= 2048:
            calls.append(list(matrix.shape))
        return original(matrix, *args, **kwargs)

    torch.linalg.eigh = wrapper
    try:
        output = solve(data, candidate)
        torch.cuda.synchronize()
    finally:
        torch.linalg.eigh = original
    return {
        "checker": list(check_implementation(data, output)),
        "finite": bool(
            torch.isfinite(output[0]).all() and torch.isfinite(output[1]).all()
        ),
        "fallbacks": calls,
    }


def elapsed(function) -> float:
    clear_l2_cache()
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    begin.record(); output = function(); end.record(); end.synchronize()
    value = float(begin.elapsed_time(end)); del output
    return value


def paired(old, new, pairs: int = 24) -> dict:
    old(); new(); new(); old(); torch.cuda.synchronize()
    baseline: list[float] = []
    candidate: list[float] = []
    savings: list[float] = []
    for index in range(pairs):
        order = ((False, old), (True, new))
        if index & 1:
            order = tuple(reversed(order))
        row = {label: elapsed(fn) for label, fn in order}
        baseline.append(row[False]); candidate.append(row[True])
        savings.append(row[False] - row[True])
    return {
        "baseline_median_ms": statistics.median(baseline),
        "candidate_median_ms": statistics.median(candidate),
        "paired_saving_median_ms": statistics.median(savings),
        "wins": sum(value > 0 for value in savings),
        "pairs": pairs,
        "baseline_samples_ms": baseline,
        "candidate_samples_ms": candidate,
        "paired_savings_ms": savings,
    }


def main() -> None:
    digest = hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()
    if digest != EXPECTED_HASH:
        raise RuntimeError(f"source drift: {digest}")
    rows = []
    actual = None
    all_safe = True
    for rotation in ROTATIONS:
        data = matrix_for(rotation)
        if rotation is None:
            actual = data
        old = validate(data, False)
        new = validate(data, True)
        safe = bool(
            new["checker"][0]
            and new["finite"]
            and new["fallbacks"] == old["fallbacks"]
        )
        rows.append(
            {"rotation": rotation, "safe": safe, "baseline": old, "candidate": new}
        )
        all_safe &= safe
        print(rotation, safe, old, new, flush=True)
        if not safe:
            break

    isolated = None
    parent = None
    if all_safe:
        # The child batch is captured directly to measure the estimator without
        # conflating it with the rest of the recursive solver.
        captured: list[torch.Tensor] = []

        def capture_stats(matrix: torch.Tensor, *, steps=3, probes=2):
            if matrix.shape[-1] == 1024:
                captured.append(matrix)
            return ORIGINAL_STATS(matrix, steps=steps, probes=probes)

        def capture_split(data: torch.Tensor, **kwargs):
            kwargs["child_lanczos_stats_fn"] = capture_stats
            return ORIGINAL_SPLIT(data, **kwargs)

        with patched(False):
            sub.spectral_split_eigh_2048 = capture_split
            try:
                sub.custom_kernel(actual)
                torch.cuda.synchronize()
            finally:
                sub.spectral_split_eigh_2048 = ORIGINAL_SPLIT
        child = captured[0]
        isolated = paired(
            lambda: ORIGINAL_STATS(child, steps=3, probes=2),
            lambda: cluster_stats(child, steps=3, probes=2),
        )
        parent = paired(
            lambda: solve(actual, False),
            lambda: solve(actual, True),
        )

    result = {
        "experiment": "E932 dense2048 child cluster4 joint two-probe Lanczos3",
        "submission_sha256": digest,
        "rows": rows,
        "all_safe": all_safe,
        "isolated_timing": isolated,
        "parent_timing": parent,
        "decision": (
            "PROMOTE"
            if parent
            and parent["paired_saving_median_ms"] >= 0.15
            and parent["wins"] >= 18
            else "NO_GO"
        ),
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
