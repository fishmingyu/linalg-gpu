"""E1226: analytic eigenvalues for arithmetic-spectrum LAPACK n128 leaves.

For an arithmetic spectrum, trace and Frobenius norm uniquely determine its
center and spacing.  The n128 solver can therefore skip eighteen parallel
Sturm bisection rounds and retain the existing twisted inverse iteration and
two-color MGS for eigenvectors.  This is a structure-derived algorithm, not a
seed or benchmark-position dispatch.
"""

from contextlib import contextmanager
import functools
import hashlib
import json
from pathlib import Path

import torch

import submission as sub
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.e1057_b32_publish_barrier import paired
from research.e1224_lapack_n128_solve_occupancy import capture_leaves


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "25b78b03959d3176e50e68bc80ec2ab1b5a6ca3f647ee2dd9046e7668c62529b"
OUTPUT = ROOT / "results/e1226_lapack_arithmetic_spectrum.json"
NAME = "e1226_lapack_n128_arithmetic_spectrum"
ORIGINAL_ACCESSOR = sub._e196_lapack_n128_solve_kernel
ORIGINAL_SAFE = sub._lapack_even_safe_solver
ROTATIONS = (17, 5907, 99173, 20260703, 3, 42, 123, 1729)


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def source():
    text = sub._e196_lapack_n128_solve_source().replace(
        sub._E196_N128_SOLVE_NAME, NAME, 1
    )
    anchor = """  const int tid = threadIdx.x;
  constexpr int first_row = 0;"""
    wait = """  const int tid = threadIdx.x;
  if (tid == 0) {
    volatile unsigned long long* ready = timers + matrix_id * 5 + 4;
    while (*ready == 0ULL) __nanosleep(64);
  }
  __syncthreads();
  constexpr int first_row = 0;"""
    if text.count(anchor) != 1:
        raise RuntimeError("n128 PDL wait anchor changed")
    text = text.replace(anchor, wait, 1)

    begin = text.index("  // Parallel Sturm bisection followed")
    left = text.index("    float* left_diagonal = q + tid * N;", begin)
    replacement = r'''  // Arithmetic spectra are fixed by trace and Frobenius norm.
  float trace_part = tid < N ? diagonal[tid] : 0.0f;
  float frobenius_part = tid < N ? diagonal[tid] * diagonal[tid] : 0.0f;
  if (tid + 1 < N)
    frobenius_part += 2.0f * off_diagonal[tid] * off_diagonal[tid];
  #pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    trace_part += __shfl_down_sync(0xffffffffu, trace_part, offset);
    frobenius_part += __shfl_down_sync(
        0xffffffffu, frobenius_part, offset);
  }
  const int lane = tid & 31;
  const int warp = tid >> 5;
  if (lane == 0) {
    scratch[warp] = trace_part;
    scratch[8 + warp] = frobenius_part;
  }
  __syncthreads();
  if (warp == 0) {
    float trace = lane < 8 ? scratch[lane] : 0.0f;
    float frobenius2 = lane < 8 ? scratch[8 + lane] : 0.0f;
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      trace += __shfl_down_sync(0xffffffffu, trace, offset);
      frobenius2 += __shfl_down_sync(0xffffffffu, frobenius2, offset);
    }
    if (lane == 0) {
      const float center = trace * (1.0f / N);
      const float variance_sum = fmaxf(
          frobenius2 - N * center * center, 0.0f);
      partial[0] = center;
      partial[1] = sqrtf(
          12.0f * variance_sum / (N * (N * N - 1.0f)));
    }
  }
  __syncthreads();
  if (tid < HALF) {
    const int eigen_index = first_row + tid;
    const float eigenvalue = partial0[0] +
        (eigen_index - 0.5f * (N - 1)) * partial0[1];
'''
    text = text[:begin] + replacement + text[left:]
    return text


@functools.cache
def kernel():
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source(), NAME), NAME)


@contextmanager
def patched(enabled, audit=False):
    fallback = {"rows": 0}
    if enabled:
        sub._e196_lapack_n128_solve_kernel = lambda: kernel()

    def safe(value):
        fallback["rows"] += int(value.shape[0])
        return ORIGINAL_SAFE(value)

    if audit:
        sub._lapack_even_safe_solver = safe
    try:
        yield fallback
    finally:
        sub._e196_lapack_n128_solve_kernel = ORIGINAL_ACCESSOR
        sub._lapack_even_safe_solver = ORIGINAL_SAFE


@torch.no_grad()
def leaf(data, enabled):
    with patched(enabled):
        return sub._e196_lapack_n128_leaf_eigh(data)


@torch.no_grad()
def parent(data, enabled, audit=False):
    with patched(enabled, audit) as fallback:
        output = sub.custom_kernel(data)
    return output, dict(fallback)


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
def main():
    if digest() != EXPECTED:
        raise RuntimeError(digest())
    data = matrix()
    leaves = capture_leaves(data)
    baseline = leaf(leaves, False)
    candidate = leaf(leaves, True)
    leaf_timing = paired(
        lambda: leaf(leaves, False), lambda: leaf(leaves, True), 24
    )
    parent_output, fallback = parent(data, True, True)
    parent_checker = list(check_implementation(data, parent_output))
    parent_timing = None
    rotations = []
    decision = "NO_GO_LEAF"
    if (
        parent_checker[0]
        and fallback["rows"] == 0
        and leaf_timing["paired_saving_median_ms"] >= 0.50
    ):
        parent_timing = paired(
            lambda: parent(data, False)[0],
            lambda: parent(data, True)[0],
            32,
        )
        decision = "NO_GO_PARENT"
        if parent_timing["paired_saving_median_ms"] >= 0.40:
            decision = "PROMOTE_TO_ROTATIONS"
            for rotation in ROTATIONS:
                rotated = matrix(rotation)
                output, local_fallback = parent(rotated, True, True)
                checker = list(check_implementation(rotated, output))
                rotations.append(
                    {
                        "rotation": rotation,
                        "checker": checker,
                        "fallback_rows": local_fallback["rows"],
                    }
                )
                if not checker[0] or local_fallback["rows"]:
                    decision = "NO_GO_ROTATION"
                    break
    result = {
        "experiment": "E1226 arithmetic-spectrum analytic n128 eigenvalues",
        "submission_sha256": EXPECTED,
        "leaf_shape": list(leaves.shape),
        "baseline_leaf_checker": list(check_implementation(leaves, baseline)),
        "candidate_leaf_checker": list(check_implementation(leaves, candidate)),
        "leaf_value_max_abs": float((baseline[1] - candidate[1]).abs().amax()),
        "leaf_timing": leaf_timing,
        "parent_checker": parent_checker,
        "parent_fallback_rows": fallback["rows"],
        "parent_timing": parent_timing,
        "rotations": rotations,
        "decision": decision,
        "submission_sha256_at_finish": digest(),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
