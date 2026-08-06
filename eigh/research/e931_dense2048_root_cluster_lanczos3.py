"""E931: cluster-DSM single-probe Lanczos3 for the dense2048 root.

Eight CTAs own 256 rows apiece.  The three Lanczos vectors remain in each
CTA's shared-memory slice; cluster DSM supplies the remote slices, and cluster
barriers provide the only cross-CTA synchronization.  This removes the
generic narrow-GEMM/reduction/tiny-EVD DAG after E930 established that one
probe is numerically sufficient at the root split.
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


EXPECTED_HASH = "801985b830d3e693b26d9b1bfe4d12c0a806353e3dec0d87b909b26aa3839f44"
OUTPUT = ROOT / "results/e931_dense2048_root_cluster_lanczos3_801985b8.json"
ROTATIONS = (
    None,
    1,
    2,
    3,
    17,
    42,
    123,
    999,
    1729,
    5907,
    65537,
    99173,
    314159,
    675891,
    20260703,
    8675309,
)
ORIGINAL_STATS = sub.stochastic_lanczos_stats
NAME = "e931_n2048_cluster8_lanczos3"


SOURCE = r'''
#include <cuda_runtime.h>
#include <cooperative_groups.h>
namespace cg = cooperative_groups;

static __device__ __forceinline__ float e931_warp_sum(float value) {
  value += __shfl_down_sync(0xffffffffu, value, 16);
  value += __shfl_down_sync(0xffffffffu, value, 8);
  value += __shfl_down_sync(0xffffffffu, value, 4);
  value += __shfl_down_sync(0xffffffffu, value, 2);
  value += __shfl_down_sync(0xffffffffu, value, 1);
  return value;
}

extern "C" __global__
__cluster_dims__(8, 1, 1)
__launch_bounds__(256, 1)
void e931_n2048_cluster8_lanczos3(
    const float* __restrict__ matrix,
    float* __restrict__ median,
    float* __restrict__ lower,
    float* __restrict__ upper) {
  constexpr int N = 2048;
  constexpr int CLUSTER = 8;
  constexpr int SLICE = N / CLUSTER;
  constexpr int WARPS = 8;
  cg::cluster_group cluster = cg::this_cluster();
  const int rank = cluster.block_rank();
  const int batch = blockIdx.x / CLUSTER;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const long long matrix_base = (long long)batch * N * N;

  __shared__ float previous[SLICE];
  __shared__ float current[SLICE];
  __shared__ float product[SLICE];
  __shared__ float warp_partial[WARPS];
  __shared__ float cta_reduction[1];
  __shared__ float root_scalar[1];
  __shared__ float root_diagonal[3];
  __shared__ float root_off[2];

  previous[tid] = 0.0f;
  current[tid] = 0.02209708691207961f;
  cluster.sync();
  float beta = 0.0f;

  #pragma unroll
  for (int step = 0; step < 3; ++step) {
    // One warp owns one row at a time so every matrix transaction is
    // contiguous across lanes.  Remote DSM reads of the current vector are
    // likewise contiguous and reused for 32 rows per warp.
    for (int local_row = warp; local_row < SLICE; local_row += WARPS) {
      const int row = rank * SLICE + local_row;
      float value = 0.0f;
      #pragma unroll
      for (int source_rank = 0; source_rank < CLUSTER; ++source_rank) {
        float* remote = cluster.map_shared_rank(current, source_rank);
        const int column_base = source_rank * SLICE;
        for (int local_column = lane; local_column < SLICE; local_column += 32) {
          const float a = matrix[
              matrix_base + (long long)row * N + column_base + local_column];
          value = fmaf(a, remote[local_column], value);
        }
      }
      value = e931_warp_sum(value);
      if (lane == 0)
        product[local_row] = value - beta * previous[local_row];
    }
    __syncthreads();

    float partial = current[tid] * product[tid];
    partial = e931_warp_sum(partial);
    if (lane == 0) warp_partial[warp] = partial;
    __syncthreads();
    if (warp == 0) {
      float value = lane < WARPS ? warp_partial[lane] : 0.0f;
      value = e931_warp_sum(value);
      if (lane == 0) cta_reduction[0] = value;
    }
    cluster.sync();
    if (rank == 0 && tid == 0) {
      float value = 0.0f;
      #pragma unroll
      for (int source_rank = 0; source_rank < CLUSTER; ++source_rank)
        value += cluster.map_shared_rank(cta_reduction, source_rank)[0];
      root_scalar[0] = value;
      root_diagonal[step] = value;
    }
    cluster.sync();
    const float alpha = cluster.map_shared_rank(root_scalar, 0)[0];

    const float residual = product[tid] - alpha * current[tid];
    product[tid] = residual;
    partial = residual * residual;
    partial = e931_warp_sum(partial);
    if (lane == 0) warp_partial[warp] = partial;
    __syncthreads();
    if (warp == 0) {
      float value = lane < WARPS ? warp_partial[lane] : 0.0f;
      value = e931_warp_sum(value);
      if (lane == 0) cta_reduction[0] = value;
    }
    cluster.sync();
    if (rank == 0 && tid == 0) {
      float value = 0.0f;
      #pragma unroll
      for (int source_rank = 0; source_rank < CLUSTER; ++source_rank)
        value += cluster.map_shared_rank(cta_reduction, source_rank)[0];
      value = sqrtf(fmaxf(value, 1.0e-40f));
      root_scalar[0] = value;
      if (step < 2) root_off[step] = value;
    }
    cluster.sync();
    const float next_beta = cluster.map_shared_rank(root_scalar, 0)[0];
    previous[tid] = current[tid];
    current[tid] = residual / next_beta;
    beta = next_beta;
    cluster.sync();
  }

  if (rank == 0 && tid == 0) {
    const float a = root_diagonal[0];
    const float d = root_diagonal[1];
    const float f = root_diagonal[2];
    const float b = root_off[0];
    const float e = root_off[1];
    const float q = (a + d + f) * (1.0f / 3.0f);
    const float aa = a - q;
    const float dd = d - q;
    const float ff = f - q;
    const float p = sqrtf(fmaxf(
        (aa * aa + dd * dd + ff * ff + 2.0f * (b * b + e * e))
            * (1.0f / 6.0f), 1.0e-30f));
    const float ia = aa / p;
    const float id = dd / p;
    const float iff = ff / p;
    const float ib = b / p;
    const float ie = e / p;
    const float determinant = ia * (id * iff - ie * ie) - ib * ib * iff;
    const float r = fminf(1.0f, fmaxf(-1.0f, 0.5f * determinant));
    const float phi = acosf(r) * (1.0f / 3.0f);
    const float maximum = q + 2.0f * p * cosf(phi);
    const float minimum = q + 2.0f * p * cosf(phi + 2.0943951023931953f);
    lower[batch] = minimum;
    upper[batch] = maximum;
    median[batch] = 3.0f * q - minimum - maximum;
  }
}
'''


@functools.cache
def kernel():
    return sub.CUDAKernel(sub._fast_nvrtc_compile(SOURCE, NAME), NAME)


@torch.no_grad()
def cluster_stats(
    matrix: torch.Tensor, *, steps: int = 3, probes: int = 2
):
    if matrix.shape[-1] != 2048 or steps != 3 or probes != 2:
        return ORIGINAL_STATS(matrix, steps=steps, probes=probes)
    batch = matrix.shape[0]
    median = torch.empty((batch,), device=matrix.device)
    lower = torch.empty_like(median)
    upper = torch.empty_like(median)
    kernel().launch(
        (batch * 8, 1, 1),
        (256, 1, 1),
        (matrix, median, lower, upper),
    )
    return median, lower, upper


@contextmanager
def patched(candidate: bool):
    sub.stochastic_lanczos_stats = cluster_stats if candidate else ORIGINAL_STATS
    try:
        yield
    finally:
        sub.stochastic_lanczos_stats = ORIGINAL_STATS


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


def elapsed(function, clear: bool = True) -> float:
    if clear:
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


def paired(old, new, pairs: int = 24, clear: bool = True) -> dict:
    old(); new(); new(); old(); torch.cuda.synchronize()
    baseline: list[float] = []
    candidate: list[float] = []
    savings: list[float] = []
    for index in range(pairs):
        order = ((False, old), (True, new))
        if index & 1:
            order = tuple(reversed(order))
        row = {label: elapsed(fn, clear=clear) for label, fn in order}
        baseline.append(row[False])
        candidate.append(row[True])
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
        isolated = paired(
            lambda: ORIGINAL_STATS(actual, steps=3, probes=2),
            lambda: cluster_stats(actual, steps=3, probes=2),
            clear=True,
        )
        parent = paired(
            lambda: solve(actual, False),
            lambda: solve(actual, True),
            clear=True,
        )
    result = {
        "experiment": "E931 dense2048 root cluster8 single-probe Lanczos3",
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
