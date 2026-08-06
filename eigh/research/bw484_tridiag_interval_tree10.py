"""Bitwise-preserving ten-level interval-tree prepass for E549 n1024.

Research only.  The prepass evaluates each unique bisection interval once for
the first ten levels and writes the resulting per-eigen brackets.  The current
split4 solve resumes from those brackets for the remaining 32 steps.  The
midpoint expression and scalar Sturm recurrence are copied verbatim.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import functools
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
FROZEN_HASH = "8031200ee20e5b190c7d410ff8ac960ce5727705513257a1131e5474b4517a1e"
DECLARED_SEED = 770002
ROTATIONS = (17, 5907, 99173, 20260703)
ORIGINAL = sub._e549_tridiag_solve1024
TREE_NAME = "bw484_tridiag1024_interval_tree10"
CONTINUE_NAME = "bw484_tridiag1024_split4_continue32"


TREE_SOURCE = rf'''
#include <cuda_runtime.h>

constexpr int N = 1024;
constexpr int LEVELS = 10;

extern "C" __global__ __launch_bounds__(1024, 1)
void {TREE_NAME}(
    const float* __restrict__ matrix,
    float* __restrict__ bracket_lower,
    float* __restrict__ bracket_upper) {{
  const int batch = blockIdx.x;
  const int tid = threadIdx.x;
  const long long mb = (long long)batch * N * N;
  __shared__ float diagonal[N];
  __shared__ float off[N];
  __shared__ float lower_a[N];
  __shared__ float upper_a[N];
  __shared__ float lower_b[N];
  __shared__ float upper_b[N];
  __shared__ int begin_a[N];
  __shared__ int end_a[N];
  __shared__ int begin_b[N];
  __shared__ int end_b[N];

  diagonal[tid] = matrix[mb + (long long)tid * N + tid];
  off[tid] = tid + 1 < N
      ? matrix[mb + (long long)(tid + 1) * N + tid] : 0.0f;
  __syncthreads();

  if (tid == 0) {{
    float lower = diagonal[0] - fabsf(off[0]);
    float upper = diagonal[0] + fabsf(off[0]);
    for (int i = 1; i < N; ++i) {{
      const float radius = fabsf(off[i - 1])
          + (i + 1 < N ? fabsf(off[i]) : 0.0f);
      lower = fminf(lower, diagonal[i] - radius);
      upper = fmaxf(upper, diagonal[i] + radius);
    }}
    lower_a[0] = lower;
    upper_a[0] = upper;
    begin_a[0] = 0;
    end_a[0] = N;
  }}
  __syncthreads();

  #pragma unroll
  for (int level = 0; level < LEVELS; ++level) {{
    const int nodes = 1 << level;
    float* lower_in = (level & 1) ? lower_b : lower_a;
    float* upper_in = (level & 1) ? upper_b : upper_a;
    int* begin_in = (level & 1) ? begin_b : begin_a;
    int* end_in = (level & 1) ? end_b : end_a;
    float* lower_out = (level & 1) ? lower_a : lower_b;
    float* upper_out = (level & 1) ? upper_a : upper_b;
    int* begin_out = (level & 1) ? begin_a : begin_b;
    int* end_out = (level & 1) ? end_a : end_b;
    if (tid < nodes) {{
      const int begin = begin_in[tid];
      const int end = end_in[tid];
      const float lower = lower_in[tid];
      const float upper = upper_in[tid];
      int split = begin;
      const float shift = 0.5f * (lower + upper);
      if (begin < end) {{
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
        split = max(begin, min(end, count));
      }}
      const int left = 2 * tid;
      const int right = left + 1;
      lower_out[left] = lower;
      upper_out[left] = shift;
      begin_out[left] = begin;
      end_out[left] = split;
      lower_out[right] = shift;
      upper_out[right] = upper;
      begin_out[right] = split;
      end_out[right] = end;
    }}
    __syncthreads();
  }}

  // Ten levels produce at most 1024 indexed nodes.  Empty nodes write
  // nothing; a repeated-eigenvalue node may own more than one eigen index.
  const int begin = begin_a[tid];
  const int end = end_a[tid];
  for (int eigen = begin; eigen < end; ++eigen) {{
    bracket_lower[(long long)batch * N + eigen] = lower_a[tid];
    bracket_upper[(long long)batch * N + eigen] = upper_a[tid];
  }}
}}
'''


def production_split4_source(name: str) -> str:
    source = (
        sub._TRIDIAG_TWISTED512_SOURCE
        .replace("constexpr int N = 512;", "constexpr int N = 1024;")
        .replace("__launch_bounds__(512, 1)", "__launch_bounds__(256, 1)")
        .replace(
            "for (int step = 0; step < 30; ++step)",
            "for (int step = 0; step < 42; ++step)",
        )
        .replace("tridiag_twisted512", name)
    )
    original = '''    const int batch = blockIdx.x;
    const int eigen = threadIdx.x;
    const long long mb = (long long)batch * N * N;
    __shared__ float diagonal[N];
    __shared__ float off[N];
    __shared__ float bounds[2];
    diagonal[eigen] = matrix[mb + (long long)eigen * N + eigen];
    off[eigen] = eigen + 1 < N
        ? matrix[mb + (long long)(eigen + 1) * N + eigen] : 0.0f;
    __syncthreads();

    if (eigen == 0) {'''
    split = '''    constexpr int SHARDS = 4;
    constexpr int EIGEN_PER_SHARD = 256;
    const int batch = blockIdx.x / SHARDS;
    const int shard = blockIdx.x - batch * SHARDS;
    const int eigen = shard * EIGEN_PER_SHARD + threadIdx.x;
    const long long mb = (long long)batch * N * N;
    __shared__ float diagonal[N];
    __shared__ float off[N];
    __shared__ float bounds[2];
    for (int item = threadIdx.x; item < N; item += blockDim.x) {
        diagonal[item] = matrix[mb + (long long)item * N + item];
        off[item] = item + 1 < N
            ? matrix[mb + (long long)(item + 1) * N + item] : 0.0f;
    }
    __syncthreads();

    if (threadIdx.x == 0) {'''
    if source.count(original) != 1:
        raise RuntimeError("production split4 source anchor changed")
    return source.replace(original, split, 1)


def continuation_source() -> str:
    source = production_split4_source(CONTINUE_NAME)
    old_signature = '''    float* __restrict__ values,
    float* __restrict__ left_workspace) {'''
    new_signature = '''    float* __restrict__ values,
    float* __restrict__ left_workspace,
    const float* __restrict__ bracket_lower,
    const float* __restrict__ bracket_upper) {'''
    if source.count(old_signature) != 1:
        raise RuntimeError("continuation signature anchor changed")
    source = source.replace(old_signature, new_signature, 1)
    old_bounds = '''    if (threadIdx.x == 0) {
        float lower = diagonal[0] - fabsf(off[0]);
        float upper = diagonal[0] + fabsf(off[0]);
        for (int i = 1; i < N; ++i) {
            const float radius = fabsf(off[i - 1])
                + (i + 1 < N ? fabsf(off[i]) : 0.0f);
            lower = fminf(lower, diagonal[i] - radius);
            upper = fmaxf(upper, diagonal[i] + radius);
        }
        bounds[0] = lower;
        bounds[1] = upper;
    }
    __syncthreads();

    float lower = bounds[0];
    float upper = bounds[1];
    #pragma unroll 1
    for (int step = 0; step < 42; ++step) {'''
    new_bounds = '''    float lower = bracket_lower[(long long)batch * N + eigen];
    float upper = bracket_upper[(long long)batch * N + eigen];
    #pragma unroll 1
    for (int step = 0; step < 32; ++step) {'''
    if source.count(old_bounds) != 1:
        raise RuntimeError("continuation bounds anchor changed")
    return source.replace(old_bounds, new_bounds, 1)


@functools.cache
def tree_kernel():
    return sub.CUDAKernel(sub._fast_nvrtc_compile(TREE_SOURCE, TREE_NAME), TREE_NAME)


@functools.cache
def continue_kernel():
    source = continuation_source()
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source, CONTINUE_NAME), CONTINUE_NAME)


@torch.no_grad()
def candidate_solve(matrix: torch.Tensor):
    batch = matrix.shape[0]
    lower = torch.empty((batch, 1024), device=matrix.device)
    upper = torch.empty_like(lower)
    vectors = torch.empty_like(matrix)
    values = torch.empty((batch, 1024), device=matrix.device)
    workspace = torch.empty_like(matrix)
    tree_kernel().launch(
        (batch, 1, 1), (1024, 1, 1), (matrix, lower, upper)
    )
    continue_kernel().launch(
        (batch * 4, 1, 1),
        (256, 1, 1),
        (matrix, vectors, values, workspace, lower, upper),
    )
    return vectors, values


@contextmanager
def patched(candidate: bool):
    sub._e549_tridiag_solve1024 = candidate_solve if candidate else ORIGINAL
    try:
        yield
    finally:
        sub._e549_tridiag_solve1024 = ORIGINAL


def source_hash() -> str:
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def matrix_for(combined_seed: int | None = None) -> torch.Tensor:
    seed = (
        benchmark_input_seed(DECLARED_SEED)
        if combined_seed is None
        else combined_seed
    )
    return generate_input(60, 1024, 2, seed, "mixed")


def exact_mask(data: torch.Tensor) -> torch.Tensor:
    _, repeated, _, stats = sub._e094_fused_n1024_route(data)
    dynamic = stats[:, 3] / stats[:, 2].clamp_min(1.0e-30)
    ratio = stats[:, 0] / stats[:, 1].clamp_min(1.0e-30).sqrt()
    dense = (dynamic > 1.0e3) & (dynamic < 1.0e6) & (ratio.abs() < 0.5)
    clustered = (dynamic < 1.01) & (ratio > 1.0) & ~repeated
    repeated = repeated & ~(dense | clustered)
    return ~(dense | repeated | clustered)


def capture_tridiagonal(data: torch.Tensor) -> torch.Tensor:
    captured = []

    def wrapper(matrix):
        captured.append(matrix.detach().clone())
        return ORIGINAL(matrix)

    sub._e549_tridiag_solve1024 = wrapper
    try:
        output = sub.custom_kernel(data)
        del output
        torch.cuda.synchronize()
    finally:
        sub._e549_tridiag_solve1024 = ORIGINAL
    if len(captured) != 1:
        raise RuntimeError(f"expected one tridiag call, got {len(captured)}")
    return captured[0]


def elapsed(function):
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    begin.record()
    output = function()
    end.record()
    end.synchronize()
    return begin.elapsed_time(end), output


def paired(functions: dict[str, object], pairs: int) -> dict:
    for function in functions.values():
        output = function()
        del output
    torch.cuda.synchronize()
    samples = {name: [] for name in functions}
    savings = []
    for pair in range(pairs):
        order = (
            ("production", "candidate")
            if pair % 2 == 0
            else ("candidate", "production")
        )
        local = {}
        for name in order:
            clear_l2_cache()
            value, output = elapsed(functions[name])
            samples[name].append(value)
            local[name] = value
            del output
        savings.append(local["production"] - local["candidate"])
    production = statistics.median(samples["production"])
    candidate = statistics.median(samples["candidate"])
    return {
        "pairs": pairs,
        "production_median_ms": production,
        "candidate_median_ms": candidate,
        "independent_reduction_fraction": 1.0 - candidate / production,
        "paired_saving_median_ms": statistics.median(savings),
        "paired_reduction_fraction": statistics.median(savings) / production,
        "candidate_faster_pairs": sum(value > 0.0 for value in savings),
        "samples_ms": samples,
        "paired_savings_ms": savings,
    }


def difference(production, candidate) -> dict:
    return {
        "vectors_max_abs": float((production[0] - candidate[0]).abs().amax()),
        "values_max_abs": float((production[1] - candidate[1]).abs().amax()),
        "vectors_bitwise_equal": bool(torch.equal(production[0], candidate[0])),
        "values_bitwise_equal": bool(torch.equal(production[1], candidate[1])),
    }


@torch.no_grad()
def exact_core(data: torch.Tensor, candidate: bool):
    exact = data[exact_mask(data)].contiguous()
    with patched(candidate):
        output = sub._e549_owned_exact1024(exact)
    return exact, output


@torch.no_grad()
def parent(data: torch.Tensor, candidate: bool):
    with patched(candidate):
        return sub.custom_kernel(data)


@torch.no_grad()
def audit_case(label: str, data: torch.Tensor) -> dict:
    exact, exact_output = exact_core(data, True)
    parent_output = parent(data, True)
    exact_check = check_implementation(exact, exact_output)
    parent_check = check_implementation(data, parent_output)
    return {
        "label": label,
        "exact_batch": exact.shape[0],
        "exact_checker": [bool(exact_check[0]), exact_check[1]],
        "parent_checker": [bool(parent_check[0]), parent_check[1]],
    }


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage-pairs", type=int, default=24)
    parser.add_argument("--parent-pairs", type=int, default=32)
    parser.add_argument(
        "--output", type=Path,
        default=ROOT / "results" / "bw484_tridiag_interval_tree10.json",
    )
    args = parser.parse_args()
    before = source_hash()
    if before != FROZEN_HASH:
        raise RuntimeError(f"source drift: expected {FROZEN_HASH}, got {before}")
    current = int(torch.cuda.current_stream().cuda_stream)
    default = int(torch.cuda.default_stream().cuda_stream)
    if current != default:
        raise RuntimeError("BW484 requires default CUDA stream")

    actual = matrix_for()
    tridiagonal = capture_tridiagonal(actual)
    print("stage24", flush=True)
    stage = paired(
        {
            "production": lambda: ORIGINAL(tridiagonal),
            "candidate": lambda: candidate_solve(tridiagonal),
        },
        args.stage_pairs,
    )
    production_output = ORIGINAL(tridiagonal)
    candidate_output = candidate_solve(tridiagonal)
    numerical = difference(production_output, candidate_output)
    stage_gate = (
        stage["paired_saving_median_ms"] >= 0.5
        and stage["candidate_faster_pairs"] >= 18
        and numerical["vectors_bitwise_equal"]
        and numerical["values_bitwise_equal"]
    )
    result = {
        "experiment": "BW484 n1024 interval-tree10 + split4 continue32",
        "submission_sha256_before": before,
        "device": {
            "logical_index": torch.cuda.current_device(),
            "name": torch.cuda.get_device_name(),
            "uuid": str(torch.cuda.get_device_properties(0).uuid),
            "current_stream": current,
            "default_stream": default,
        },
        "candidate": {
            "tree_levels": 10,
            "continuation_steps": 32,
            "tree_block_threads": 1024,
            "continuation_shards": 4,
            "continuation_threads": 256,
        },
        "tridiagonal_shape": list(tridiagonal.shape),
        "stage_24_pair": stage,
        "numerical": numerical,
        "stage_gate_ge_0p5ms_bitwise": stage_gate,
        "case_audit": [],
        "parent_32_pair": None,
    }
    if stage_gate:
        cases = [("actual", actual)] + [
            (f"rotation_{seed}", matrix_for(_combine(DECLARED_SEED, seed)))
            for seed in ROTATIONS
        ]
        for label, data in cases:
            print("audit", label, flush=True)
            result["case_audit"].append(audit_case(label, data))
        guard = all(
            row["exact_checker"][0] and row["parent_checker"][0]
            for row in result["case_audit"]
        )
        result["guard_gate"] = guard
        if guard:
            print("parent32", flush=True)
            result["parent_32_pair"] = paired(
                {
                    "production": lambda: parent(actual, False),
                    "candidate": lambda: parent(actual, True),
                },
                args.parent_pairs,
            )
    else:
        result["guard_gate"] = None

    parent_row = result["parent_32_pair"]
    promote = bool(
        stage_gate
        and result.get("guard_gate")
        and parent_row
        and parent_row["paired_reduction_fraction"] >= 0.005
        and parent_row["candidate_faster_pairs"] >= 24
    )
    result["decision"] = "PROMOTE" if promote else "REJECT"
    after = source_hash()
    result["submission_sha256_after"] = after
    result["submission_modified"] = before != after
    if before != after:
        raise RuntimeError(f"submission changed: {before} -> {after}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({
        "stage": {
            key: value for key, value in stage.items()
            if key not in ("samples_ms", "paired_savings_ms")
        },
        "numerical": numerical,
        "stage_gate": stage_gate,
        "guard_gate": result.get("guard_gate"),
        "parent": None if parent_row is None else {
            key: value for key, value in parent_row.items()
            if key not in ("samples_ms", "paired_savings_ms")
        },
        "decision": result["decision"],
        "hash": after,
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
