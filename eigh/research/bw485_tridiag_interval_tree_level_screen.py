"""Stage-only 6/8/12-level screens for the BW484 interval tree."""

from __future__ import annotations

import functools
import hashlib
import json
from pathlib import Path

import torch

import submission as sub
from eval import _combine
from reference import check_implementation
import research.bw484_tridiag_interval_tree10 as base


ROOT = Path(__file__).resolve().parents[1]
FROZEN_HASH = "8031200ee20e5b190c7d410ff8ac960ce5727705513257a1131e5474b4517a1e"
LEVELS = (6, 8, 12)


def source_hash() -> str:
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


@functools.cache
def tree_kernel(levels: int):
    name = f"bw485_tridiag1024_interval_tree{levels}"
    source = (
        base.TREE_SOURCE
        .replace("constexpr int LEVELS = 10;", f"constexpr int LEVELS = {levels};")
        .replace(base.TREE_NAME, name)
    )
    old = '''  const int begin = begin_a[tid];
  const int end = end_a[tid];
  for (int eigen = begin; eigen < end; ++eigen) {
    bracket_lower[(long long)batch * N + eigen] = lower_a[tid];
    bracket_upper[(long long)batch * N + eigen] = upper_a[tid];
  }'''
    new = '''  if (tid < (1 << LEVELS)) {
    const int begin = begin_a[tid];
    const int end = end_a[tid];
    for (int eigen = begin; eigen < end; ++eigen) {
      bracket_lower[(long long)batch * N + eigen] = lower_a[tid];
      bracket_upper[(long long)batch * N + eigen] = upper_a[tid];
    }
  }'''
    if source.count(old) != 1:
        raise RuntimeError("tree output guard anchor changed")
    source = source.replace(old, new, 1)
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source, name), name)


REFINE2_NAME = "bw485_tridiag1024_bracket_refine2"
REFINE2_SOURCE = rf'''
#include <cuda_runtime.h>
constexpr int N = 1024;
extern "C" __global__ __launch_bounds__(1024, 1)
void {REFINE2_NAME}(
    const float* __restrict__ matrix,
    float* __restrict__ bracket_lower,
    float* __restrict__ bracket_upper) {{
  const int batch = blockIdx.x;
  const int eigen = threadIdx.x;
  const long long mb = (long long)batch * N * N;
  __shared__ float diagonal[N];
  __shared__ float off[N];
  diagonal[eigen] = matrix[mb + (long long)eigen * N + eigen];
  off[eigen] = eigen + 1 < N
      ? matrix[mb + (long long)(eigen + 1) * N + eigen] : 0.0f;
  __syncthreads();
  float lower = bracket_lower[(long long)batch * N + eigen];
  float upper = bracket_upper[(long long)batch * N + eigen];
  #pragma unroll 1
  for (int step = 0; step < 2; ++step) {{
    const float shift = 0.5f * (lower + upper);
    float pivot = diagonal[0] - shift;
    int count = pivot < 0.0f;
    #pragma unroll 1
    for (int row = 1; row < N; ++row) {{
      if (fabsf(pivot) < 1.0e-12f)
        pivot = copysignf(1.0e-12f, pivot == 0.0f ? -1.0f : pivot);
      pivot = diagonal[row] - shift
          - off[row - 1] * off[row - 1] / pivot;
      count += pivot < 0.0f;
    }}
    if (count <= eigen) lower = shift;
    else upper = shift;
  }}
  bracket_lower[(long long)batch * N + eigen] = lower;
  bracket_upper[(long long)batch * N + eigen] = upper;
}}
'''


@functools.cache
def refine2_kernel():
    return sub.CUDAKernel(
        sub._fast_nvrtc_compile(REFINE2_SOURCE, REFINE2_NAME), REFINE2_NAME
    )


@functools.cache
def continue_kernel(levels: int):
    name = f"bw485_tridiag1024_split4_continue{42 - levels}"
    source = (
        base.continuation_source()
        .replace(base.CONTINUE_NAME, name)
        .replace(
            "for (int step = 0; step < 32; ++step)",
            f"for (int step = 0; step < {42 - levels}; ++step)",
        )
    )
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source, name), name)


@torch.no_grad()
def candidate_solve(matrix: torch.Tensor, levels: int):
    batch = matrix.shape[0]
    lower = torch.empty((batch, 1024), device=matrix.device)
    upper = torch.empty_like(lower)
    vectors = torch.empty_like(matrix)
    values = torch.empty((batch, 1024), device=matrix.device)
    workspace = torch.empty_like(matrix)
    tree_levels = min(levels, 10)
    tree_kernel(tree_levels).launch(
        (batch, 1, 1), (1024, 1, 1), (matrix, lower, upper)
    )
    if levels == 12:
        refine2_kernel().launch(
            (batch, 1, 1), (1024, 1, 1), (matrix, lower, upper)
        )
    continue_kernel(levels).launch(
        (batch * 4, 1, 1),
        (256, 1, 1),
        (matrix, vectors, values, workspace, lower, upper),
    )
    return vectors, values


def difference(production, candidate):
    return {
        "vectors_max_abs": float((production[0] - candidate[0]).abs().amax()),
        "values_max_abs": float((production[1] - candidate[1]).abs().amax()),
        "vectors_bitwise_equal": bool(torch.equal(production[0], candidate[0])),
        "values_bitwise_equal": bool(torch.equal(production[1], candidate[1])),
    }


@torch.no_grad()
def parent(data: torch.Tensor, levels: int | None):
    original = sub._e549_tridiag_solve1024
    sub._e549_tridiag_solve1024 = (
        original if levels is None else lambda matrix: candidate_solve(matrix, levels)
    )
    try:
        return sub.custom_kernel(data)
    finally:
        sub._e549_tridiag_solve1024 = original


@torch.no_grad()
def main() -> None:
    before = source_hash()
    if before != FROZEN_HASH:
        raise RuntimeError(f"source drift: {before}")
    current = int(torch.cuda.current_stream().cuda_stream)
    default = int(torch.cuda.default_stream().cuda_stream)
    if current != default:
        raise RuntimeError("requires default stream")
    actual = base.matrix_for()
    tridiagonal = base.capture_tridiagonal(actual)
    production_output = base.ORIGINAL(tridiagonal)
    screens = {}
    for levels in LEVELS:
        print("screen", levels, flush=True)
        row = base.paired(
            {
                "production": lambda: base.ORIGINAL(tridiagonal),
                "candidate": lambda levels=levels: candidate_solve(
                    tridiagonal, levels
                ),
            },
            12,
        )
        candidate_output = candidate_solve(tridiagonal, levels)
        row["numerical"] = difference(production_output, candidate_output)
        screens[str(levels)] = row

    eligible = [
        (int(level), row)
        for level, row in screens.items()
        if row["paired_saving_median_ms"] > 0.25
        and row["candidate_faster_pairs"] >= 9
        and row["numerical"]["vectors_bitwise_equal"]
        and row["numerical"]["values_bitwise_equal"]
    ]
    best_level, best = max(
        ((int(level), row) for level, row in screens.items()),
        key=lambda item: item[1]["paired_saving_median_ms"],
    )
    result = {
        "experiment": "BW485 interval-tree level screen",
        "submission_sha256_before": before,
        "device": {
            "logical_index": torch.cuda.current_device(),
            "name": torch.cuda.get_device_name(),
            "uuid": str(torch.cuda.get_device_properties(0).uuid),
            "current_stream": current,
            "default_stream": default,
        },
        "tridiagonal_shape": list(tridiagonal.shape),
        "screens_12_pair": screens,
        "best_level": best_level,
        "best_saving_ms": best["paired_saving_median_ms"],
        "expanded": False,
        "best_24_pair": None,
        "case_audit": [],
        "parent_32_pair": None,
    }
    if eligible:
        selected_level, _ = max(
            eligible, key=lambda item: item[1]["paired_saving_median_ms"]
        )
        result["expanded"] = True
        print("best24", selected_level, flush=True)
        result["best_24_pair"] = base.paired(
            {
                "production": lambda: base.ORIGINAL(tridiagonal),
                "candidate": lambda: candidate_solve(
                    tridiagonal, selected_level
                ),
            },
            24,
        )
        cases = [("actual", actual)] + [
            (
                f"rotation_{seed}",
                base.matrix_for(_combine(base.DECLARED_SEED, seed)),
            )
            for seed in base.ROTATIONS
        ]
        for label, data in cases:
            candidate_parent = parent(data, selected_level)
            check = check_implementation(data, candidate_parent)
            result["case_audit"].append(
                {"label": label, "checker": [bool(check[0]), check[1]]}
            )
        if all(row["checker"][0] for row in result["case_audit"]):
            print("parent32", selected_level, flush=True)
            result["parent_32_pair"] = base.paired(
                {
                    "production": lambda: parent(actual, None),
                    "candidate": lambda: parent(actual, selected_level),
                },
                32,
            )
    result["decision"] = (
        "EXPANDED" if result["expanded"] else "REJECT_ALL_BELOW_0P25MS"
    )
    after = source_hash()
    result["submission_sha256_after"] = after
    result["submission_modified"] = before != after
    if after != before:
        raise RuntimeError(f"submission changed: {before} -> {after}")
    output = ROOT / "results" / "bw485_tridiag_interval_tree_level_screen.json"
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({
        "screens": {
            level: {
                "production_median_ms": row["production_median_ms"],
                "candidate_median_ms": row["candidate_median_ms"],
                "paired_saving_median_ms": row["paired_saving_median_ms"],
                "candidate_faster_pairs": row["candidate_faster_pairs"],
                "bitwise": (
                    row["numerical"]["vectors_bitwise_equal"]
                    and row["numerical"]["values_bitwise_equal"]
                ),
            }
            for level, row in screens.items()
        },
        "best_level": best_level,
        "best_saving_ms": best["paired_saving_median_ms"],
        "expanded": result["expanded"],
        "decision": result["decision"],
        "hash": after,
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
