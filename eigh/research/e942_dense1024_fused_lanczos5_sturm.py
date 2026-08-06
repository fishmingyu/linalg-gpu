"""E942: keep dense1024 child Lanczos5 and fuse its 5x5 quadrature.

The large recurrence is unchanged.  A scalar Sturm bisection recovers the
five ordered Ritz nodes in the producing CTA, and the Jacobi three-term
recurrence recovers the squared first eigenvector components needed by the
weighted spectral median.  This replaces diag_embed, torch.linalg.eigh, and
the following pointwise reduction with a few scalar operations.
"""

from __future__ import annotations

from contextlib import contextmanager
from eval import _combine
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
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


EXPECTED_HASH = "9f91a3eec35a3d3a07cd9a49519e312fe85a3d9caf448b3be291141599ff78a7"
OUTPUT = ROOT / "results/e942_dense1024_fused_lanczos5_sturm_9f91a3ee.json"
ORIGINAL = sub._e192_fused_n512_lanczos5
NAME = "e942_n512_fused_lanczos5_sturm"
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


def build_source() -> str:
    source = (
        sub._E096_LANCZOS3_SOURCE.replace(sub._E096_LANCZOS3_NAME, NAME)
        .replace("constexpr int N = 352;", "constexpr int N = 512;")
        .replace("0.05330017908890261f", "0.04419417382415922f")
        .replace("__shared__ float diagonal[3];", "__shared__ float diagonal[5];")
        .replace("__shared__ float off[2];", "__shared__ float off[4];")
        .replace("step < 3", "step < 5")
        .replace("step < 2 && tid == 0", "step < 4 && tid == 0")
    )
    marker = 'extern "C" __global__ __launch_bounds__(512, 1)\n'
    helpers = r'''
static __device__ __forceinline__ int e942_sturm_count(
    const float* diagonal, const float* off, double shift) {
  double pivot = (double)diagonal[0] - shift;
  if (fabs(pivot) < 1.0e-30) pivot = -1.0e-30;
  int count = pivot < 0.0;
  #pragma unroll
  for (int index = 1; index < 5; ++index) {
    const double coupling = (double)off[index - 1];
    pivot = (double)diagonal[index] - shift
        - coupling * coupling / pivot;
    if (fabs(pivot) < 1.0e-30) pivot = -1.0e-30;
    count += pivot < 0.0;
  }
  return count;
}

static __device__ __forceinline__ double e942_node(
    const float* diagonal, const float* off, int order,
    double global_lower, double global_upper) {
  double lower = global_lower;
  double upper = global_upper;
  #pragma unroll 1
  for (int iteration = 0; iteration < 48; ++iteration) {
    const double middle = 0.5 * (lower + upper);
    if (e942_sturm_count(diagonal, off, middle) <= order)
      lower = middle;
    else
      upper = middle;
  }
  return 0.5 * (lower + upper);
}

'''
    if source.count(marker) != 1:
        raise RuntimeError("E942 launch marker changed")
    source = source.replace(marker, helpers + marker, 1)
    analytic = source.index(
        "  if (tid == 0) {\n    const float a = diagonal[0];"
    )
    tail = r'''  if (tid == 0) {
    double global_lower = 1.0e300;
    double global_upper = -1.0e300;
    #pragma unroll
    for (int index = 0; index < 5; ++index) {
      const double radius = (index > 0 ? fabs((double)off[index - 1]) : 0.0)
          + (index < 4 ? fabs((double)off[index]) : 0.0);
      global_lower = fmin(global_lower, (double)diagonal[index] - radius);
      global_upper = fmax(global_upper, (double)diagonal[index] + radius);
    }
    const double padding = fmax(
        1.0e-12, (global_upper - global_lower) * 1.0e-7);
    global_lower -= padding;
    global_upper += padding;

    double nodes[5];
    double weights[5];
    double weight_sum = 0.0;
    #pragma unroll
    for (int order = 0; order < 5; ++order) {
      const double node = e942_node(
          diagonal, off, order, global_lower, global_upper);
      nodes[order] = node;
      double previous = 0.0;
      double component = 1.0;
      double norm = 1.0;
      #pragma unroll
      for (int row = 0; row < 4; ++row) {
        double coupling = (double)off[row];
        if (fabs(coupling) < 1.0e-30)
          coupling = copysign(1.0e-30, coupling == 0.0 ? 1.0 : coupling);
        const double next = ((node - (double)diagonal[row]) * component
            - (row > 0 ? (double)off[row - 1] * previous : 0.0))
            / coupling;
        previous = component;
        component = next;
        norm = fma(component, component, norm);
      }
      weights[order] = 1.0 / norm;
      weight_sum += weights[order];
    }

    double cumulative = 0.0;
    double selected = nodes[4];
    #pragma unroll
    for (int index = 0; index < 5; ++index) {
      cumulative += weights[index] / weight_sum;
      if (cumulative >= 0.5) {
        selected = nodes[index];
        break;
      }
    }
    median[batch] = (float)selected;
    lower[batch] = (float)nodes[0];
    upper[batch] = (float)nodes[4];
  }
}
'''
    return source[:analytic] + tail


SOURCE = build_source()


@cache
def kernel():
    return sub.CUDAKernel(sub._fast_nvrtc_compile(SOURCE, NAME), NAME)


@torch.no_grad()
def candidate(matrix: torch.Tensor, *, steps: int = 5, probes: int = 1):
    if matrix.shape[-1] != 512 or steps != 5:
        return ORIGINAL(matrix, steps=steps, probes=probes)
    batch = matrix.shape[0]
    median = torch.empty((batch,), device=matrix.device)
    lower = torch.empty_like(median)
    upper = torch.empty_like(median)
    dense_flags = torch.empty((batch,), device=matrix.device, dtype=torch.bool)
    kernel().launch(
        (batch, 1, 1),
        (512, 1, 1),
        (matrix, median, lower, upper, dense_flags),
    )
    return median, lower, upper


@contextmanager
def patched(enabled: bool):
    sub._e192_fused_n512_lanczos5 = candidate if enabled else ORIGINAL
    try:
        yield
    finally:
        sub._e192_fused_n512_lanczos5 = ORIGINAL


def matrix_for(rotation: int | None = None) -> torch.Tensor:
    declared = 75342 if rotation is None else _combine(75342, rotation)
    return generate_input(60, 1024, 2, benchmark_input_seed(declared), "dense")


@torch.no_grad()
def solve(data: torch.Tensor, enabled: bool):
    with patched(enabled):
        return sub.custom_kernel(data)


@torch.no_grad()
def validate(data: torch.Tensor, enabled: bool) -> dict:
    original_eigh = torch.linalg.eigh
    large_fallbacks = []
    eigh_calls = []

    def wrapper(matrix, *args, **kwargs):
        eigh_calls.append(list(matrix.shape))
        if matrix.shape[-1] >= 1024:
            large_fallbacks.append(list(matrix.shape))
        return original_eigh(matrix, *args, **kwargs)

    torch.linalg.eigh = wrapper
    try:
        output = solve(data, enabled)
        torch.cuda.synchronize()
    finally:
        torch.linalg.eigh = original_eigh
    return {
        "checker": list(check_implementation(data, output)),
        "finite": bool(
            torch.isfinite(output[0]).all() and torch.isfinite(output[1]).all()
        ),
        "large_fallbacks": large_fallbacks,
        "eigh_calls": eigh_calls,
    }


def elapsed(function) -> float:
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


def paired(functions: dict[str, object], pairs: int = 24) -> dict:
    names = tuple(functions)
    for function in functions.values():
        function()
    torch.cuda.synchronize()
    samples = {name: [] for name in names}
    savings = []
    for index in range(pairs):
        order = names if not (index & 1) else tuple(reversed(names))
        row = {}
        for name in order:
            row[name] = elapsed(functions[name])
            samples[name].append(row[name])
        savings.append(row[names[0]] - row[names[1]])
    return {
        "median_ms": {
            name: statistics.median(values) for name, values in samples.items()
        },
        "samples_ms": samples,
        "paired_savings_ms": savings,
        "median_paired_saving_ms": statistics.median(savings),
        "candidate_wins": sum(value > 0.0 for value in savings),
        "pairs": pairs,
    }


@torch.no_grad()
def main() -> None:
    digest = hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()
    if digest != EXPECTED_HASH:
        raise RuntimeError(f"source drift: {digest}")
    actual = matrix_for()

    captured = []

    def capture(matrix, **kwargs):
        if not captured:
            captured.append(matrix.detach().clone())
        return ORIGINAL(matrix, **kwargs)

    sub._e192_fused_n512_lanczos5 = capture
    try:
        sub.custom_kernel(actual)
        torch.cuda.synchronize()
    finally:
        sub._e192_fused_n512_lanczos5 = ORIGINAL
    child = captured[0]
    reference_stats = ORIGINAL(child)
    fused_stats = candidate(child)
    torch.cuda.synchronize()
    stat_delta = {
        name: float((fused_stats[index] - reference_stats[index]).abs().max())
        for index, name in enumerate(("median", "lower", "upper"))
    }

    rows = []
    all_safe = True
    for rotation in ROTATIONS:
        data = matrix_for(rotation)
        baseline = validate(data, False)
        trial = validate(data, True)
        safe = bool(
            trial["checker"][0]
            and trial["finite"]
            and trial["large_fallbacks"] == baseline["large_fallbacks"]
        )
        rows.append(
            {
                "rotation": rotation,
                "safe": safe,
                "baseline": baseline,
                "candidate": trial,
            }
        )
        all_safe &= safe
        print(rotation, safe, baseline, trial, flush=True)
        if not safe:
            break

    isolated = paired(
        {"baseline": lambda: ORIGINAL(child), "candidate": lambda: candidate(child)}
    ) if all_safe else None
    parent = paired(
        {"baseline": lambda: solve(actual, False), "candidate": lambda: solve(actual, True)}
    ) if all_safe else None
    promote = bool(
        parent
        and parent["median_paired_saving_ms"] >= 0.08
        and parent["candidate_wins"] >= 20
    )
    result = {
        "experiment": "E942 dense1024 fused Lanczos5 Sturm quadrature",
        "submission_sha256": digest,
        "stats_max_abs_delta": stat_delta,
        "rows": rows,
        "all_safe": all_safe,
        "isolated_timing": isolated,
        "parent_timing": parent,
        "decision": "PROMOTE" if promote else "NO_GO",
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
