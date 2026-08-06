"""E926: one n1024 CTA jointly evaluates both Lanczos3 probes.

Unlike E923/E868, the two recurrences share every matrix load.  The emitted
3x3 coefficients feed the unchanged tiny EVD and weighted-median reduction,
so this is an execution refactor rather than a one-probe approximation.
"""

from __future__ import annotations

from contextlib import contextmanager
from eval import _combine
import functools
import hashlib
import inspect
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
OUTPUT = ROOT / "results/e926_dense2048_child_joint_two_probe_801985b8.json"
ORIGINAL_SPLIT = sub.spectral_split_eigh_2048
ROTATIONS = (None, 17, 5907, 99173, 20260703, 314159, 675891)
NAME = "e926_n1024_joint_two_probe_lanczos3"


SOURCE = r'''
#include <cuda_runtime.h>

static __device__ __forceinline__ float e926_warp_sum(float value) {
  value += __shfl_down_sync(0xffffffffu, value, 16);
  value += __shfl_down_sync(0xffffffffu, value, 8);
  value += __shfl_down_sync(0xffffffffu, value, 4);
  value += __shfl_down_sync(0xffffffffu, value, 2);
  value += __shfl_down_sync(0xffffffffu, value, 1);
  return value;
}

extern "C" __global__ __launch_bounds__(512, 1)
void e926_n1024_joint_two_probe_lanczos3(
    const float* __restrict__ matrix,
    float* __restrict__ diagonal_out,
    float* __restrict__ off_out) {
  constexpr int N = 1024;
  constexpr int WARPS = 16;
  const int batch = blockIdx.x;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const long long base = (long long)batch * N * N;
  __shared__ float previous[2][N];
  __shared__ float current[2][N];
  __shared__ float product[2][N];
  __shared__ float warp_partial[2][WARPS];
  __shared__ float scalar[2];
  __shared__ float diagonal[2][3];
  __shared__ float off[2][2];

  for (int row = tid; row < N; row += blockDim.x) {
    previous[0][row] = 0.0f;
    previous[1][row] = 0.0f;
    current[0][row] = 0.03125f;
    current[1][row] = (row & 1) ? -0.03125f : 0.03125f;
  }
  __syncthreads();
  float beta0 = 0.0f;
  float beta1 = 0.0f;

  #pragma unroll
  for (int step = 0; step < 3; ++step) {
    for (int row = warp; row < N; row += WARPS) {
      float value0 = 0.0f;
      float value1 = 0.0f;
      for (int column = lane; column < N; column += 32) {
        const float a = matrix[base + (long long)row * N + column];
        value0 = fmaf(a, current[0][column], value0);
        value1 = fmaf(a, current[1][column], value1);
      }
      value0 = e926_warp_sum(value0);
      value1 = e926_warp_sum(value1);
      if (lane == 0) {
        product[0][row] = value0 - beta0 * previous[0][row];
        product[1][row] = value1 - beta1 * previous[1][row];
      }
    }
    __syncthreads();

    #pragma unroll
    for (int probe = 0; probe < 2; ++probe) {
      float partial = 0.0f;
      for (int row = tid; row < N; row += blockDim.x)
        partial = fmaf(current[probe][row], product[probe][row], partial);
      partial = e926_warp_sum(partial);
      if (lane == 0) warp_partial[probe][warp] = partial;
      __syncthreads();
      if (warp == 0) {
        float value = lane < WARPS ? warp_partial[probe][lane] : 0.0f;
        value = e926_warp_sum(value);
        if (lane == 0) scalar[probe] = value;
      }
      __syncthreads();
      if (tid == 0) diagonal[probe][step] = scalar[probe];
    }

    float norm0 = 0.0f;
    float norm1 = 0.0f;
    const float alpha0 = scalar[0];
    const float alpha1 = scalar[1];
    for (int row = tid; row < N; row += blockDim.x) {
      const float value0 = product[0][row] - alpha0 * current[0][row];
      const float value1 = product[1][row] - alpha1 * current[1][row];
      product[0][row] = value0;
      product[1][row] = value1;
      norm0 = fmaf(value0, value0, norm0);
      norm1 = fmaf(value1, value1, norm1);
    }
    norm0 = e926_warp_sum(norm0);
    norm1 = e926_warp_sum(norm1);
    if (lane == 0) {
      warp_partial[0][warp] = norm0;
      warp_partial[1][warp] = norm1;
    }
    __syncthreads();
    if (warp == 0) {
      float value0 = lane < WARPS ? warp_partial[0][lane] : 0.0f;
      float value1 = lane < WARPS ? warp_partial[1][lane] : 0.0f;
      value0 = e926_warp_sum(value0);
      value1 = e926_warp_sum(value1);
      if (lane == 0) {
        scalar[0] = sqrtf(fmaxf(value0, 1.0e-40f));
        scalar[1] = sqrtf(fmaxf(value1, 1.0e-40f));
      }
    }
    __syncthreads();
    const float next_beta0 = scalar[0];
    const float next_beta1 = scalar[1];
    if (step < 2 && tid == 0) {
      off[0][step] = next_beta0;
      off[1][step] = next_beta1;
    }
    for (int row = tid; row < N; row += blockDim.x) {
      previous[0][row] = current[0][row];
      previous[1][row] = current[1][row];
      current[0][row] = product[0][row] / next_beta0;
      current[1][row] = product[1][row] / next_beta1;
    }
    beta0 = next_beta0;
    beta1 = next_beta1;
    __syncthreads();
  }

  if (tid < 6) {
    const int probe = tid / 3;
    const int index = tid - probe * 3;
    diagonal_out[(batch * 2 + probe) * 3 + index] = diagonal[probe][index];
  }
  if (tid < 4) {
    const int probe = tid / 2;
    const int index = tid - probe * 2;
    off_out[(batch * 2 + probe) * 2 + index] = off[probe][index];
  }
}
'''


@functools.cache
def kernel():
    return sub.CUDAKernel(sub._fast_nvrtc_compile(SOURCE, NAME), NAME)


@torch.no_grad()
def joint_stats(matrix: torch.Tensor, *, steps: int = 3, probes: int = 2):
    if matrix.shape[-1] != 1024 or steps != 3 or probes != 2:
        return sub.stochastic_lanczos_stats(matrix, steps=steps, probes=probes)
    batch = matrix.shape[0]
    diagonal = torch.empty((batch * 2, 3), device=matrix.device)
    off_diagonal = torch.empty((batch * 2, 2), device=matrix.device)
    kernel().launch(
        (batch, 1, 1),
        (512, 1, 1),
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


def build_candidate():
    source = inspect.getsource(ORIGINAL_SPLIT).replace(
        "def spectral_split_eigh_2048(", "def e926_spectral_split_eigh_2048(", 1
    )
    anchor = "                orthogonalize_fn=orthogonalize_fn,\n"
    if source.count(anchor) != 1:
        raise RuntimeError("spectral split anchor changed")
    source = source.replace(
        anchor, anchor + "                lanczos_stats_fn=_E926_STATS,\n", 1
    )
    namespace = dict(sub.__dict__)
    namespace["_E926_STATS"] = joint_stats
    exec(compile(source, __file__, "exec"), namespace)
    return namespace["e926_spectral_split_eigh_2048"]


CANDIDATE = build_candidate()


@contextmanager
def patched(candidate: bool):
    sub.spectral_split_eigh_2048 = CANDIDATE if candidate else ORIGINAL_SPLIT
    try:
        yield
    finally:
        sub.spectral_split_eigh_2048 = ORIGINAL_SPLIT


def matrix_for(rotation: int | None = None):
    declared = 224466 if rotation is None else _combine(224466, rotation)
    return generate_input(8, 2048, 1, benchmark_input_seed(declared), "dense")


@torch.no_grad()
def solve(data, candidate):
    with patched(candidate):
        return sub.custom_kernel(data)


@torch.no_grad()
def validate(data, candidate):
    original = torch.linalg.eigh
    calls = []
    def wrapper(matrix, *args, **kwargs):
        if matrix.shape[-1] >= 2048:
            calls.append(list(matrix.shape))
        return original(matrix, *args, **kwargs)
    torch.linalg.eigh = wrapper
    try:
        output = solve(data, candidate); torch.cuda.synchronize()
    finally:
        torch.linalg.eigh = original
    return {
        "checker": list(check_implementation(data, output)),
        "finite": bool(torch.isfinite(output[0]).all() and torch.isfinite(output[1]).all()),
        "fallbacks": calls,
    }


def elapsed(fn):
    clear_l2_cache()
    begin = torch.cuda.Event(enable_timing=True); end = torch.cuda.Event(enable_timing=True)
    begin.record(); output = fn(); end.record(); end.synchronize()
    value = float(begin.elapsed_time(end)); del output
    return value


def paired(data, pairs=24):
    old = lambda: solve(data, False); new = lambda: solve(data, True)
    old(); new(); new(); old(); torch.cuda.synchronize()
    baseline, candidate, savings = [], [], []
    for index in range(pairs):
        order = ((False, old), (True, new))
        if index & 1: order = tuple(reversed(order))
        row = {label: elapsed(fn) for label, fn in order}
        baseline.append(row[False]); candidate.append(row[True]); savings.append(row[False] - row[True])
    return {
        "baseline_median_ms": statistics.median(baseline),
        "candidate_median_ms": statistics.median(candidate),
        "paired_saving_median_ms": statistics.median(savings),
        "wins": sum(x > 0 for x in savings), "pairs": pairs,
        "baseline_samples_ms": baseline, "candidate_samples_ms": candidate,
        "paired_savings_ms": savings,
    }


def main():
    digest = hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()
    if digest != EXPECTED_HASH: raise RuntimeError(f"source drift: {digest}")
    rows = []; actual = None; all_safe = True
    for rotation in ROTATIONS:
        data = matrix_for(rotation)
        if rotation is None: actual = data
        old = validate(data, False); new = validate(data, True)
        safe = bool(new["checker"][0] and new["finite"] and new["fallbacks"] == old["fallbacks"])
        rows.append({"rotation": rotation, "safe": safe, "baseline": old, "candidate": new})
        all_safe &= safe
        print(rotation, safe, old, new, flush=True)
        if not safe: break
    timing = paired(actual) if all_safe else None
    result = {
        "experiment": "E926 dense2048 child joint two-probe Lanczos3",
        "submission_sha256": digest, "rows": rows, "all_safe": all_safe,
        "timing": timing,
        "decision": "PROMOTE" if timing and timing["paired_saving_median_ms"] >= 0.15 and timing["wins"] >= 18 else "NO_GO",
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
