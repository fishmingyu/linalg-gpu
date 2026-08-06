"""Rank-revealing pivoted-Cholesky whitening for repeated512 spaces."""

from __future__ import annotations

import contextlib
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
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


EXPECTED_HASH = "20eae6dc0b3a4f7dfa43f66df2dbc112d071524a7b1d47c3219674a150af7582"
OUTPUT = ROOT / "results/e741_repeated_pivoted_cholesky.json"
ORIGINAL = sub.mixed_repeated_krylov_eigh
ROTATIONS = (17, 5907, 99173, 20260703, 1, 65536, 7919, 3, 271828)
NAME = "e741_pivoted_cholesky40_rank32"
SOURCE = r'''
#include <cuda_runtime.h>

extern "C" __global__ __launch_bounds__(64, 2)
void e741_pivoted_cholesky40_rank32(
    const float* __restrict__ gram,
    long long* __restrict__ pivots,
    float* __restrict__ lower,
    int batch_count) {
  const int batch = blockIdx.x;
  const int tid = threadIdx.x;
  if (batch >= batch_count) return;
  constexpr int N = 40;
  constexpr int R = 32;
  __shared__ float l[N * R];
  __shared__ float diagonal[64];
  __shared__ int selected[64];
  __shared__ float reduce_value[64];
  __shared__ int reduce_index[64];
  __shared__ int pivot_shared;
  __shared__ float pivot_value_shared;

  if (tid < N) {
    diagonal[tid] = fmaxf(gram[(long long)batch * N * N + tid * N + tid], 0.0f);
    selected[tid] = 0;
  }
  for (int index = tid; index < N * R; index += 64) l[index] = 0.0f;
  __syncthreads();

  #pragma unroll 1
  for (int column = 0; column < R; ++column) {
    float candidate = -1.0e30f;
    int candidate_index = tid;
    if (tid < N && !selected[tid]) candidate = diagonal[tid];
    reduce_value[tid] = candidate;
    reduce_index[tid] = candidate_index;
    __syncthreads();
    for (int offset = 32; offset > 0; offset >>= 1) {
      if (tid < offset) {
        const float other = reduce_value[tid + offset];
        const int other_index = reduce_index[tid + offset];
        if (other > reduce_value[tid]
            || (other == reduce_value[tid] && other_index < reduce_index[tid])) {
          reduce_value[tid] = other;
          reduce_index[tid] = other_index;
        }
      }
      __syncthreads();
    }
    if (tid == 0) {
      const int pivot = reduce_index[0];
      pivot_shared = pivot;
      selected[pivot] = 1;
      pivots[(long long)batch * R + column] = (long long)pivot;
      pivot_value_shared = sqrtf(fmaxf(diagonal[pivot], 1.0e-20f));
    }
    __syncthreads();
    const int pivot = pivot_shared;
    const float pivot_value = pivot_value_shared;
    if (tid < N) {
      float value = 0.0f;
      if (!selected[tid] || tid == pivot) {
        value = gram[(long long)batch * N * N + tid * N + pivot];
        #pragma unroll 1
        for (int previous = 0; previous < column; ++previous)
          value -= l[tid * R + previous] * l[pivot * R + previous];
        value /= pivot_value;
        if (tid == pivot) value = pivot_value;
        l[tid * R + column] = value;
        if (tid != pivot)
          diagonal[tid] = fmaxf(diagonal[tid] - value * value, 0.0f);
      }
    }
    __syncthreads();
    if (tid <= column) {
      lower[((long long)batch * R + column) * R + tid] =
          l[pivot * R + tid];
    }
    __syncthreads();
  }
}
'''


def source_hash():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


@functools.cache
def pivot_kernel():
    return sub.CUDAKernel(sub._fast_nvrtc_compile(SOURCE, NAME), NAME)


@torch.no_grad()
def pivot_whiten(spaces: torch.Tensor) -> torch.Tensor:
    batch, rows, columns = spaces.shape
    if columns != 40:
        raise ValueError("pivoted whitening requires width40")
    gram = spaces.mT @ spaces
    pivots = torch.empty((batch, 32), device=spaces.device, dtype=torch.int64)
    lower = torch.empty((batch, 32, 32), device=spaces.device, dtype=spaces.dtype)
    pivot_kernel().launch(
        (batch, 1, 1), (64, 1, 1), (gram, pivots, lower, batch)
    )
    selected = spaces.gather(
        2, pivots[:, None, :].expand(-1, rows, -1)
    )
    return torch.linalg.solve_triangular(
        lower, selected.mT, upper=False, left=True
    ).mT


def build_candidate():
    source = inspect.getsource(ORIGINAL).replace(
        "def mixed_repeated_krylov_eigh(",
        "def e741_repeated_pivoted_cholesky(",
        1,
    )
    old = '''    gram_values, gram_vectors = torch.linalg.eigh(spaces.mT @ spaces)
    keep_values = gram_values[:, -width:].clamp_min(1e-12)
    keep_vectors = gram_vectors[:, :, -width:] / keep_values.sqrt()[:, None, :]
    spaces = spaces @ keep_vectors
'''
    new = '''    spaces = _e741_pivot_whiten(spaces)
'''
    if source.count(old) != 1:
        raise RuntimeError("repeated whitening anchor changed")
    source = source.replace(old, new, 1)
    namespace = dict(sub.__dict__)
    namespace["_e741_pivot_whiten"] = pivot_whiten
    exec(compile(source, __file__, "exec"), namespace)
    return namespace["e741_repeated_pivoted_cholesky"]


CANDIDATE = build_candidate()


def matrix_for(rotation=None):
    declared = 770001 if rotation is None else _combine(770001, rotation)
    return generate_input(
        640, 512, 2, benchmark_input_seed(declared), "mixed"
    ), declared


def subgroup(matrix):
    mask = sub.mixed_profile_masks(matrix)["repeated"]
    return matrix[mask].contiguous()


@contextlib.contextmanager
def candidate_enabled(enabled):
    sub.mixed_repeated_krylov_eigh = CANDIDATE if enabled else ORIGINAL
    try:
        yield
    finally:
        sub.mixed_repeated_krylov_eigh = ORIGINAL


@torch.no_grad()
def parent(matrix, candidate):
    with candidate_enabled(candidate):
        return sub.custom_kernel(matrix)


def checked(data, output):
    result = check_implementation(data, output)
    finite = bool(
        torch.isfinite(output[0]).all().item()
        and torch.isfinite(output[1]).all().item()
    )
    return {"passed": bool(result[0] and finite), "checker": result,
            "finite": finite}


def elapsed(function):
    clear_l2_cache()
    start = torch.cuda.Event(enable_timing=True)
    stop = torch.cuda.Event(enable_timing=True)
    start.record()
    output = function()
    stop.record()
    stop.synchronize()
    value = float(start.elapsed_time(stop))
    del output
    return value


def paired(old, new, pairs):
    for fn in (old, new, new, old):
        output = fn()
        del output
    torch.cuda.synchronize()
    samples = {"production": [], "candidate": []}
    savings = []
    for index in range(pairs):
        order = (("production", old), ("candidate", new))
        if index & 1:
            order = tuple(reversed(order))
        row = {}
        for label, fn in order:
            row[label] = elapsed(fn)
            samples[label].append(row[label])
        savings.append(row["production"] - row["candidate"])
    return {
        "pairs": pairs,
        "production_median_ms": statistics.median(samples["production"]),
        "candidate_median_ms": statistics.median(samples["candidate"]),
        "median_paired_saving_ms": statistics.median(savings),
        "candidate_wins": sum(x > 0 for x in savings),
        "samples_ms": samples,
        "paired_savings_ms": savings,
    }


@torch.no_grad()
def main():
    if source_hash() != EXPECTED_HASH:
        raise RuntimeError(f"source drift: {source_hash()}")
    actual, _ = matrix_for()
    repeated = subgroup(actual)
    output = CANDIDATE(repeated)
    actual_stage = checked(repeated, output)
    parent_output = parent(actual, True)
    actual_parent = checked(actual, parent_output)
    timing = paired(lambda: ORIGINAL(repeated), lambda: CANDIDATE(repeated), 24)
    print(actual_stage, actual_parent, timing, flush=True)
    rows = []
    safe = actual_stage["passed"] and actual_parent["passed"]
    if safe and timing["median_paired_saving_ms"] >= 0.2:
        for rotation in ROTATIONS:
            matrix, declared = matrix_for(rotation)
            local = subgroup(matrix)
            stage_output = CANDIDATE(local)
            full_output = parent(matrix, True)
            row = {
                "rotation": rotation,
                "declared_seed": declared,
                "count": int(local.shape[0]),
                "stage": checked(local, stage_output),
                "parent": checked(matrix, full_output),
            }
            rows.append(row)
            safe &= row["stage"]["passed"] and row["parent"]["passed"]
            print(row, flush=True)
    parent_timing = None
    if safe and len(rows) == len(ROTATIONS):
        parent_timing = paired(
            lambda: parent(actual, False), lambda: parent(actual, True), 32
        )
    decision = bool(
        safe and parent_timing
        and parent_timing["median_paired_saving_ms"] >= 0.4
        and parent_timing["candidate_wins"] >= 24
    )
    result = {
        "experiment": "E741 repeated512 pivoted-Cholesky rank32 whitening",
        "submission_sha256": source_hash(),
        "actual_stage": actual_stage,
        "actual_parent": actual_parent,
        "stage_timing": timing,
        "rows": rows,
        "safe": safe,
        "parent_timing": parent_timing,
        "decision": "GO" if decision else "NO_GO",
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
