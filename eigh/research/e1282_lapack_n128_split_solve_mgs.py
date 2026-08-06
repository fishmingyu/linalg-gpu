"""E1282: split the register/shared-heavy LAPACK n128 solve and MGS.

The production solve combines Sturm bisection, twisted inverse iteration, a
64-KiB shared Q, and adjacent-pair MGS.  NCU reports 128 registers/thread,
82 KiB shared, 25% occupancy, and only 22.5% eligible schedulers.  This
prototype keeps the same 18-step Sturm/twisted algorithm but stores the left
LDL workspace globally and runs the two-color adjacent MGS in a small second
kernel.  The reducer and compact-WY replay are unchanged.
"""

from contextlib import contextmanager
from functools import lru_cache
import ctypes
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
EXPECTED = "41dc2d4d799b4f5ff11734e79ec6ca8c42f391cddedc4b0c1446a4cb53fe2758"
OUTPUT = ROOT / "results/e1282_lapack_n128_split_solve_mgs.json"
ORIGINAL_LEAF = sub._e196_lapack_n128_leaf_eigh
N = 128


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def solve_source(min_blocks):
    name = f"e1282_n128_twisted18_mb{min_blocks}"
    source = sub._TRIDIAG_TWISTED512_SOURCE
    replacements = (
        ("constexpr int N = 512;", "constexpr int N = 128;"),
        (
            "__launch_bounds__(512, 1)",
            f"__launch_bounds__(128, {min_blocks})",
        ),
        ("tridiag_twisted512", name),
        ("for (int step = 0; step < 30; ++step)",
         "for (int step = 0; step < 18; ++step)"),
    )
    for old, new in replacements:
        if source.count(old) != 1:
            raise RuntimeError(f"solve source anchor changed: {old}")
        source = source.replace(old, new, 1)
    signature = """    const float* __restrict__ matrix,
    float* __restrict__ vectors,
    float* __restrict__ values,
    float* __restrict__ left_workspace) {"""
    new_signature = """    const float* __restrict__ diagonal_input,
    const float* __restrict__ off_input,
    float* __restrict__ vectors,
    float* __restrict__ values,
    float* __restrict__ left_workspace,
    const unsigned long long* __restrict__ timers) {"""
    if source.count(signature) != 1:
        raise RuntimeError("solve signature anchor changed")
    source = source.replace(signature, new_signature, 1)
    header = """    const int batch = blockIdx.x;
    const int eigen = threadIdx.x;
    const long long mb = (long long)batch * N * N;
    __shared__ float diagonal[N];
    __shared__ float off[N];
    __shared__ float bounds[2];
    diagonal[eigen] = matrix[mb + (long long)eigen * N + eigen];
    off[eigen] = eigen + 1 < N
        ? matrix[mb + (long long)(eigen + 1) * N + eigen] : 0.0f;
    __syncthreads();"""
    new_header = """    const int batch = blockIdx.x;
    const int eigen = threadIdx.x;
    if (eigen == 0) {
        volatile const unsigned long long* ready = timers + batch * 5 + 4;
        while (*ready == 0ULL) __nanosleep(64);
    }
    __syncthreads();
    const long long mb = (long long)batch * N * N;
    __shared__ float diagonal[N];
    __shared__ float off[N];
    __shared__ float bounds[2];
    diagonal[eigen] = diagonal_input[(long long)batch * N + eigen];
    off[eigen] = off_input[(long long)batch * N + eigen];
    __syncthreads();"""
    if source.count(header) != 1:
        raise RuntimeError("solve input anchor changed")
    return name, source.replace(header, new_header, 1)


@lru_cache(maxsize=None)
def solve_kernel(min_blocks):
    name, source = solve_source(min_blocks)
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source, name), name)


MGS_NAME = "e1282_n128_adjacent_two_color_mgs"
MGS_SOURCE = r'''
#include <cuda_runtime.h>
extern "C" __global__ __launch_bounds__(256, 4)
void e1282_n128_adjacent_two_color_mgs(
    float* __restrict__ q,
    const float* __restrict__ values,
    int batch) {
  constexpr int N = 128;
  const int matrix = blockIdx.x;
  if (matrix >= batch) return;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  float* local_q = q + (long long)matrix * N * N;
  const float* local_l = values + (long long)matrix * N;
  #pragma unroll
  for (int parity = 0; parity < 2; ++parity) {
    for (int column = 1 + parity + 2 * warp;
         column < N; column += 16) {
      const float gap = local_l[column] - local_l[column - 1];
      if (gap < 5.0e-3f) {
        float dot = 0.0f;
        #pragma unroll
        for (int row = lane; row < N; row += 32)
          dot = fmaf(local_q[row * N + column - 1],
                     local_q[row * N + column], dot);
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1)
          dot += __shfl_down_sync(0xffffffffu, dot, offset);
        dot = __shfl_sync(0xffffffffu, dot, 0);
        const float inverse = rsqrtf(fmaxf(1.0f - dot * dot, 1.0e-12f));
        #pragma unroll
        for (int row = lane; row < N; row += 32)
          local_q[row * N + column] =
              (local_q[row * N + column]
               - dot * local_q[row * N + column - 1]) * inverse;
      }
    }
    __syncthreads();
  }
}
'''


@lru_cache(maxsize=1)
def mgs_kernel():
    return sub.CUDAKernel(sub._fast_nvrtc_compile(MGS_SOURCE, MGS_NAME), MGS_NAME)


def attributes(kernel):
    library = sub._fast_ctypes_driver()
    library.cuFuncGetAttribute.restype = ctypes.c_int
    library.cuFuncGetAttribute.argtypes = [
        ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_void_p
    ]
    result = {}
    for label, attribute in (
        ("max_threads", 0), ("static_shared", 1),
        ("local_bytes", 3), ("registers", 4),
    ):
        value = ctypes.c_int()
        error = library.cuFuncGetAttribute(
            ctypes.byref(value), attribute, kernel._func
        )
        if error:
            raise RuntimeError((label, error))
        result[label] = value.value
    return result


@torch.no_grad()
def candidate_leaf(data, min_blocks):
    batch = data.shape[0]
    saved = torch.empty_like(data)
    diagonal = torch.empty(data.shape[:-1], device=data.device)
    off_diagonal = torch.empty_like(diagonal)
    vectors = torch.empty_like(data)
    values = torch.empty_like(diagonal)
    workspace = torch.empty_like(data)
    timers = torch.zeros((batch, 5), device=data.device, dtype=torch.int64)
    sub._e196_lapack_n128_reduce_kernel().launch(
        (batch, 1, 1),
        (256, 1, 1),
        (data, saved, diagonal, off_diagonal, timers),
        shared_mem=sub._E196_N128_REDUCE_SHARED_BYTES,
    )
    solve_kernel(min_blocks).launch_pdl(
        (batch, 1, 1),
        (128, 1, 1),
        (diagonal, off_diagonal, vectors, values, workspace, timers),
        shared_mem=0,
    )
    mgs_kernel().launch(
        (batch, 1, 1), (256, 1, 1), (vectors, values, batch)
    )
    vectors = sub._tensor_wy_backtransform_saved_(
        vectors, saved, factor_warps=2, block_cols=128
    )
    return vectors, values


@contextmanager
def patched(min_blocks):
    if min_blocks is not None:
        sub._e196_lapack_n128_leaf_eigh = (
            lambda data: candidate_leaf(data, min_blocks)
        )
    try:
        yield
    finally:
        sub._e196_lapack_n128_leaf_eigh = ORIGINAL_LEAF


def matrix(rotation=None):
    declared = 780001 if rotation is None else _combine(780001, rotation)
    return generate_input(
        640,
        512,
        0,
        benchmark_input_seed(declared),
        "lapack_dense_even_spectrum",
    )


@torch.no_grad()
def parent(data, min_blocks):
    with patched(min_blocks):
        return sub.custom_kernel(data)


@torch.no_grad()
def capture_leaves(data):
    captured = []

    def wrapper(value):
        if value.shape[0] > 16 and not captured:
            captured.append(value.detach().clone())
        return ORIGINAL_LEAF(value)

    sub._e196_lapack_n128_leaf_eigh = wrapper
    try:
        output = sub.custom_kernel(data)
        del output
        torch.cuda.synchronize()
    finally:
        sub._e196_lapack_n128_leaf_eigh = ORIGINAL_LEAF
    if len(captured) != 1:
        raise RuntimeError(f"captured {len(captured)} leaf batches")
    return captured[0]


def elapsed(function):
    clear_l2_cache()
    begin, end = torch.cuda.Event(True), torch.cuda.Event(True)
    begin.record()
    output = function()
    end.record()
    end.synchronize()
    milliseconds = float(begin.elapsed_time(end))
    del output
    return milliseconds


def paired(base, candidate, pairs=24):
    base(); candidate(); torch.cuda.synchronize()
    a, b, savings = [], [], []
    for index in range(pairs):
        order = ((0, base), (1, candidate)) if not index & 1 else (
            (1, candidate), (0, base)
        )
        local = {}
        for key, function in order:
            local[key] = elapsed(function)
        a.append(local[0]); b.append(local[1]); savings.append(local[0] - local[1])
    return {
        "base_median_ms": statistics.median(a),
        "candidate_median_ms": statistics.median(b),
        "paired_saving_median_ms": statistics.median(savings),
        "wins": sum(value > 0 for value in savings),
        "pairs": pairs,
        "base_samples_ms": a,
        "candidate_samples_ms": b,
        "paired_savings_ms": savings,
    }


@torch.no_grad()
def main():
    if digest() != EXPECTED:
        raise RuntimeError(digest())
    data = matrix()
    leaves = capture_leaves(data)
    base_leaf = ORIGINAL_LEAF(leaves)
    variants = {}
    for min_blocks in (4, 8, 12):
        try:
            candidate = candidate_leaf(leaves, min_blocks)
            leaf_difference = {
                "vectors_max_abs": float(
                    (base_leaf[0] - candidate[0]).abs().amax()
                ),
                "values_max_abs": float(
                    (base_leaf[1] - candidate[1]).abs().amax()
                ),
            }
            parent_output = parent(data, min_blocks)
            checker = list(check_implementation(data, parent_output))
            del parent_output
            timing = paired(
                lambda: ORIGINAL_LEAF(leaves),
                lambda mb=min_blocks: candidate_leaf(leaves, mb),
                24,
            )
            variants[str(min_blocks)] = {
                "attributes": attributes(solve_kernel(min_blocks)),
                "mgs_attributes": attributes(mgs_kernel()),
                "leaf_difference": leaf_difference,
                "parent_checker": checker,
                "leaf_timing": timing,
            }
        except Exception as error:
            torch.cuda.synchronize()
            variants[str(min_blocks)] = {
                "error": f"{type(error).__name__}: {error}"
            }
    eligible = [
        (row["leaf_timing"]["paired_saving_median_ms"], int(label))
        for label, row in variants.items()
        if row.get("parent_checker", [False])[0]
        and row["leaf_timing"]["paired_saving_median_ms"] >= 0.25
    ]
    selected = max(eligible)[1] if eligible else None
    parent_timing = None
    rotations = []
    if selected is not None:
        parent_timing = paired(
            lambda: parent(data, None),
            lambda: parent(data, selected),
            32,
        )
        if parent_timing["paired_saving_median_ms"] >= 0.20:
            for rotation in (17, 5907, 99173, 20260703, 3, 5, 11, 42):
                rotated = matrix(rotation)
                check = list(
                    check_implementation(rotated, parent(rotated, selected))
                )
                rotations.append({"rotation": rotation, "checker": check})
                if not check[0]:
                    break
    result = {
        "experiment": "E1282 LAPACK n128 split solve/MGS",
        "submission_sha256": digest(),
        "leaf_shape": list(leaves.shape),
        "variants": variants,
        "selected": selected,
        "parent_timing": parent_timing,
        "rotations": rotations,
        "kill_criterion": "leaf saving below 0.25 ms or parent saving below 0.20 ms",
        "decision": (
            "PROMOTE"
            if len(rotations) == 8
            and all(row["checker"][0] for row in rotations)
            else "NO_GO"
        ),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
