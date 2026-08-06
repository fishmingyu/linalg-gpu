"""Rank-revealing pivoted-Cholesky112->64 for mixed1024 repeated rows."""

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


EXPECTED_HASH = "09d8469850f76c4e9d4fe55215ae39f83b1fe847aa5303fca3b6e364b32678f7"
OUTPUT = ROOT / "results/e744_repeated1024_pivoted_cholesky.json"
ORIGINAL = sub.mixed_repeated_krylov_eigh
ORIGINAL_PARTITION = sub._mixed_1024_repeated_partitioned
ROTATIONS = (17, 5907, 99173, 20260703, 1, 65536, 7919, 3)
NAME = "e744_pivoted_cholesky112_rank64"
SOURCE = r'''
#include <cuda_runtime.h>

extern "C" __global__ __launch_bounds__(128, 2)
void e744_pivoted_cholesky112_rank64(
    const float* __restrict__ gram,
    long long* __restrict__ pivots,
    float* __restrict__ lower,
    int batch_count) {
  const int batch = blockIdx.x;
  const int tid = threadIdx.x;
  if (batch >= batch_count) return;
  constexpr int N = 112;
  constexpr int R = 64;
  __shared__ float l[N * R];
  __shared__ float diagonal[128];
  __shared__ int selected[128];
  __shared__ float reduce_value[128];
  __shared__ int reduce_index[128];
  __shared__ int pivot_shared;
  __shared__ float pivot_value_shared;

  if (tid < N) {
    diagonal[tid] = fmaxf(
        gram[(long long)batch * N * N + tid * N + tid], 0.0f);
    selected[tid] = 0;
  }
  for (int index = tid; index < N * R; index += 128)
    l[index] = 0.0f;
  __syncthreads();

  #pragma unroll 1
  for (int column = 0; column < R; ++column) {
    float candidate = -1.0e30f;
    int candidate_index = tid;
    if (tid < N && !selected[tid]) candidate = diagonal[tid];
    reduce_value[tid] = candidate;
    reduce_index[tid] = candidate_index;
    __syncthreads();
    for (int offset = 64; offset > 0; offset >>= 1) {
      if (tid < offset) {
        const float other = reduce_value[tid + offset];
        const int other_index = reduce_index[tid + offset];
        if (other > reduce_value[tid]
            || (other == reduce_value[tid]
                && other_index < reduce_index[tid])) {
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
          diagonal[tid] = fmaxf(
              diagonal[tid] - value * value, 0.0f);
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
def pivot_whiten(spaces):
    batch, rows, columns = spaces.shape
    if columns != 112:
        raise ValueError("expected width112")
    gram = spaces.mT @ spaces
    pivots = torch.empty((batch, 64), device=spaces.device, dtype=torch.int64)
    lower = torch.empty((batch, 64, 64), device=spaces.device, dtype=spaces.dtype)
    pivot_kernel().launch(
        (batch, 1, 1), (128, 1, 1), (gram, pivots, lower, batch)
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
        "def e744_repeated1024_pivoted_cholesky(",
        1,
    )
    old = '''    else:
        gram_values, gram_vectors = torch.linalg.eigh(spaces.mT @ spaces)
        keep_values = gram_values[:, -width:].clamp_min(1e-12)
        keep_vectors = (
            gram_vectors[:, :, -width:]
            / keep_values.sqrt()[:, None, :]
        )
        spaces = spaces @ keep_vectors
'''
    new = '''    elif n == 1024 and seed_width == 112:
        spaces = _e744_pivot_whiten(spaces)
    else:
        gram_values, gram_vectors = torch.linalg.eigh(spaces.mT @ spaces)
        keep_values = gram_values[:, -width:].clamp_min(1e-12)
        keep_vectors = (
            gram_vectors[:, :, -width:]
            / keep_values.sqrt()[:, None, :]
        )
        spaces = spaces @ keep_vectors
'''
    if source.count(old) != 1:
        raise RuntimeError("whitening anchor changed")
    source = source.replace(old, new, 1)
    correction_anchor = '''    values = nodes.repeat_interleave(width).expand(batch, -1).contiguous()
    if n == 512 and seed_width == 40:
'''
    correction_replacement = '''    values = nodes.repeat_interleave(width).expand(batch, -1).contiguous()
    if ((n == 512 and seed_width == 40)
            or (n == 1024 and seed_width == 112)):
'''
    if source.count(correction_anchor) != 1:
        raise RuntimeError("Sylvester correction anchor changed")
    source = source.replace(
        correction_anchor, correction_replacement, 1
    )
    namespace = dict(sub.__dict__)
    namespace["_e744_pivot_whiten"] = pivot_whiten
    exec(compile(source, __file__, "exec"), namespace)
    return namespace["e744_repeated1024_pivoted_cholesky"]


CANDIDATE = build_candidate()


def build_skip_outer_partition():
    source = inspect.getsource(ORIGINAL_PARTITION).replace(
        "def _mixed_1024_repeated_partitioned(",
        "def e744_mixed_1024_repeated_partitioned(",
        1,
    )
    old = '''            q, l = mixed_repeated_krylov_eigh(local, seed_width=112)
            torch.set_float32_matmul_precision("highest")
            identity = torch.eye(1024, device=data.device).expand(
                local.shape[0], -1, -1
            )
            q = 0.5 * q @ (3.0 * identity - q.mT @ q)
            torch.set_float32_matmul_precision(previous)
'''
    new = '''            q, l = mixed_repeated_krylov_eigh(local, seed_width=112)
            torch.set_float32_matmul_precision(previous)
'''
    if source.count(old) != 1:
        raise RuntimeError("outer repeated Newton anchor changed")
    source = source.replace(old, new, 1)
    namespace = dict(sub.__dict__)
    namespace["mixed_repeated_krylov_eigh"] = CANDIDATE
    exec(compile(source, __file__, "exec"), namespace)
    return namespace["e744_mixed_1024_repeated_partitioned"]


SKIP_OUTER_PARTITION = build_skip_outer_partition()


def matrix_for(rotation=None):
    declared = 770002 if rotation is None else _combine(770002, rotation)
    return generate_input(
        60, 1024, 2, benchmark_input_seed(declared), "mixed"
    ), declared


@contextlib.contextmanager
def variant(enabled):
    sub.mixed_repeated_krylov_eigh = CANDIDATE if enabled else ORIGINAL
    sub._mixed_1024_repeated_partitioned = (
        SKIP_OUTER_PARTITION if enabled else ORIGINAL_PARTITION
    )
    try:
        yield
    finally:
        sub.mixed_repeated_krylov_eigh = ORIGINAL
        sub._mixed_1024_repeated_partitioned = ORIGINAL_PARTITION


@torch.no_grad()
def parent(matrix, enabled):
    with variant(enabled):
        return sub.custom_kernel(matrix)


@torch.no_grad()
def capture_repeated(matrix):
    captured = []

    def capture(data, *, seed_width=40):
        if seed_width == 112:
            captured.append(data.detach().clone())
        return ORIGINAL(data, seed_width=seed_width)

    sub.mixed_repeated_krylov_eigh = capture
    try:
        output = sub.custom_kernel(matrix)
        torch.cuda.synchronize()
        del output
    finally:
        sub.mixed_repeated_krylov_eigh = ORIGINAL
    if len(captured) != 1:
        raise RuntimeError(f"expected one repeated call, got {len(captured)}")
    return captured[0]


@torch.no_grad()
def corrected_stage(local, enabled):
    function = CANDIDATE if enabled else ORIGINAL
    q, l = function(local, seed_width=112)
    if enabled:
        return q, l
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    identity = torch.eye(1024, device=local.device).expand(local.shape[0], -1, -1)
    q = 0.5 * q @ (3.0 * identity - q.mT @ q)
    torch.set_float32_matmul_precision(previous)
    return q, l


def checked(data, output):
    result = check_implementation(data, output)
    finite = bool(torch.isfinite(output[0]).all() and torch.isfinite(output[1]).all())
    return {"passed": bool(result[0] and finite), "checker": result, "finite": finite}


def elapsed(function):
    clear_l2_cache()
    start, stop = torch.cuda.Event(True), torch.cuda.Event(True)
    start.record(); output = function(); stop.record(); stop.synchronize()
    value = float(start.elapsed_time(stop)); del output; return value


def paired(old, new, pairs):
    for fn in (old, new, new, old):
        output = fn(); del output
    torch.cuda.synchronize()
    samples = {"production": [], "candidate": []}; savings = []
    for index in range(pairs):
        order = (("production", old), ("candidate", new))
        if index & 1: order = tuple(reversed(order))
        row = {}
        for label, fn in order:
            row[label] = elapsed(fn); samples[label].append(row[label])
        savings.append(row["production"] - row["candidate"])
    return {
        "pairs": pairs,
        "production_median_ms": statistics.median(samples["production"]),
        "candidate_median_ms": statistics.median(samples["candidate"]),
        "median_paired_saving_ms": statistics.median(savings),
        "candidate_wins": sum(x > 0 for x in savings),
        "samples_ms": samples, "paired_savings_ms": savings,
    }


@torch.no_grad()
def main():
    if source_hash() != EXPECTED_HASH:
        raise RuntimeError(f"source drift: {source_hash()}")
    actual, _ = matrix_for(); local = capture_repeated(actual)
    stage_output = corrected_stage(local, True)
    parent_output = parent(actual, True)
    stage_check = checked(local, stage_output)
    parent_check = checked(actual, parent_output)
    stage_timing = paired(
        lambda: corrected_stage(local, False),
        lambda: corrected_stage(local, True), 24,
    )
    print(stage_check, parent_check, stage_timing, flush=True)
    rows = []; safe = stage_check["passed"] and parent_check["passed"]
    if safe and stage_timing["median_paired_saving_ms"] >= 0.3:
        for rotation in ROTATIONS:
            matrix, declared = matrix_for(rotation)
            repeated = capture_repeated(matrix)
            stage = corrected_stage(repeated, True)
            full = parent(matrix, True)
            row = {
                "rotation": rotation, "declared_seed": declared,
                "count": int(repeated.shape[0]),
                "stage": checked(repeated, stage),
                "parent": checked(matrix, full),
            }
            rows.append(row); print(row, flush=True)
            safe &= row["stage"]["passed"] and row["parent"]["passed"]
    parent_timing = None
    if safe and len(rows) == len(ROTATIONS):
        parent_timing = paired(
            lambda: parent(actual, False), lambda: parent(actual, True), 24
        )
    go = bool(safe and parent_timing
              and parent_timing["median_paired_saving_ms"] >= 0.5
              and parent_timing["candidate_wins"] >= 18)
    result = {
        "experiment": "E744 mixed1024 repeated pivoted-Cholesky112->64",
        "submission_sha256": source_hash(), "count": int(local.shape[0]),
        "stage_check": stage_check, "parent_check": parent_check,
        "stage_timing": stage_timing, "rows": rows, "safe": safe,
        "parent_timing": parent_timing, "decision": "GO" if go else "NO_GO",
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
