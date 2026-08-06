"""E945: one-warp cyclic Jacobi for dense512's fixed 8x8 boundary RR."""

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


EXPECTED_HASH = "c5179495727ed8de36910e2da574341ca02f92d3792fcdb7a45fe8a9749a3d4e"
OUTPUT = ROOT / "results/e945_dense512_n8_jacobi_dbac0241.json"
ORIGINAL_EIGH = torch.linalg.eigh
SWEEPS = (3, 4, 5, 6, 8)
ROTATIONS = (
    None, 1, 2, 3, 17, 42, 123, 999, 1729, 5907,
    65537, 99173, 314159, 675891, 20260703, 8675309,
)


def source(sweeps: int) -> tuple[str, str]:
    name = f"e945_n8_warp_jacobi_s{sweeps}"
    text = rf'''
#include <cuda_runtime.h>

extern "C" __global__ __launch_bounds__(32, 8)
void {name}(
    const float* __restrict__ input,
    float* __restrict__ vectors,
    float* __restrict__ values,
    int batch) {{
  constexpr int N = 8;
  constexpr int PAIRS = 4;
  constexpr int SWEEPS = {sweeps};
  const int matrix = (int)blockIdx.x;
  const int tid = (int)threadIdx.x;
  if (matrix >= batch) return;
  const long long base = (long long)matrix * N * N;
  __shared__ double a[N * N];
  __shared__ double q[N * N];
  __shared__ double cosine[PAIRS];
  __shared__ double sine[PAIRS];
  __shared__ int order[N];
  __shared__ int next_order[N];
  __shared__ int sorted[N];

  for (int index = tid; index < N * N; index += 32) {{
    const int row = index / N;
    const int column = index - row * N;
    // Match torch.linalg.eigh's UPLO='L' contract exactly.
    a[index] = (double)(row >= column
        ? input[base + index]
        : input[base + (long long)column * N + row]);
    q[index] = row == column ? 1.0 : 0.0;
  }}
  if (tid < N) order[tid] = tid;
  __syncwarp();

  #pragma unroll
  for (int sweep = 0; sweep < SWEEPS; ++sweep) {{
    #pragma unroll
    for (int round = 0; round < N - 1; ++round) {{
      if (tid < PAIRS) {{
        const int p = order[tid];
        const int r = order[N - 1 - tid];
        const double app = a[p * N + p];
        const double arr = a[r * N + r];
        const double apr = 0.5 * (a[p * N + r] + a[r * N + p]);
        double c = 1.0;
        double s = 0.0;
        const double threshold = 1.0e-13
            * sqrt(fmax(fabs(app * arr), 1.0e-300));
        if (fabs(apr) > threshold) {{
          const double tau = (arr - app) / (2.0 * apr);
          const double t = copysign(
              1.0 / (fabs(tau) + sqrt(1.0 + tau * tau)), tau);
          c = 1.0 / sqrt(1.0 + t * t);
          s = t * c;
        }}
        cosine[tid] = c;
        sine[tid] = s;
      }}
      __syncwarp();

      const int row = tid / PAIRS;
      const int pair = tid - row * PAIRS;
      const int p = order[pair];
      const int r = order[N - 1 - pair];
      const double c = cosine[pair];
      const double s = sine[pair];
      double x = a[row * N + p];
      double y = a[row * N + r];
      a[row * N + p] = fmaf(-s, y, c * x);
      a[row * N + r] = fmaf(s, x, c * y);
      __syncwarp();

      const int column = row;
      x = a[p * N + column];
      y = a[r * N + column];
      a[p * N + column] = fmaf(-s, y, c * x);
      a[r * N + column] = fmaf(s, x, c * y);
      __syncwarp();

      x = q[row * N + p];
      y = q[row * N + r];
      q[row * N + p] = fmaf(-s, y, c * x);
      q[row * N + r] = fmaf(s, x, c * y);
      __syncwarp();

      if (tid < N) {{
        if (tid == 0) next_order[tid] = order[tid];
        else if (tid == 1) next_order[tid] = order[N - 1];
        else next_order[tid] = order[tid - 1];
      }}
      __syncwarp();
      if (tid < N) order[tid] = next_order[tid];
      __syncwarp();
    }}
  }}

  if (tid == 0) {{
    #pragma unroll
    for (int index = 0; index < N; ++index) sorted[index] = index;
    #pragma unroll
    for (int index = 1; index < N; ++index) {{
      const int item = sorted[index];
      const double value = a[item * N + item];
      int position = index;
      while (position > 0
          && a[sorted[position - 1] * N + sorted[position - 1]] > value) {{
        sorted[position] = sorted[position - 1];
        --position;
      }}
      sorted[position] = item;
    }}
  }}
  __syncwarp();
  for (int index = tid; index < N * N; index += 32) {{
    const int row = index / N;
    const int column = index - row * N;
    vectors[base + index] = (float)q[row * N + sorted[column]];
  }}
  if (tid < N)
    values[matrix * N + tid] = (float)a[sorted[tid] * N + sorted[tid]];
}}
'''
    return text, name


@cache
def kernel(sweeps: int):
    text, name = source(sweeps)
    return sub.CUDAKernel(sub._fast_nvrtc_compile(text, name), name)


@torch.no_grad()
def jacobi8(matrix: torch.Tensor, sweeps: int):
    vectors = torch.empty_like(matrix)
    values = torch.empty(matrix.shape[:-1], device=matrix.device)
    kernel(sweeps).launch(
        (matrix.shape[0], 1, 1),
        (32, 1, 1),
        (matrix, vectors, values, matrix.shape[0]),
    )
    return vectors, values


def matrix_for(rotation: int | None = None) -> torch.Tensor:
    declared = 1029 if rotation is None else _combine(1029, rotation)
    return generate_input(640, 512, 2, benchmark_input_seed(declared), "dense")


@contextmanager
def patched(sweeps: int | None, capture: dict | None = None):
    calls = []

    def wrapper(matrix, *args, **kwargs):
        calls.append(list(matrix.shape))
        if tuple(matrix.shape) == (640, 8, 8):
            if capture is not None and "matrix" not in capture:
                capture["matrix"] = matrix.detach().clone()
            if sweeps is not None:
                vectors, values = jacobi8(matrix, sweeps)
                return values, vectors
        return ORIGINAL_EIGH(matrix, *args, **kwargs)

    torch.linalg.eigh = wrapper
    try:
        yield calls
    finally:
        torch.linalg.eigh = ORIGINAL_EIGH


@torch.no_grad()
def solve(data: torch.Tensor, sweeps: int | None, capture=None):
    with patched(sweeps, capture) as calls:
        output = sub.custom_kernel(data)
        torch.cuda.synchronize()
    return output, calls


@torch.no_grad()
def validate(data: torch.Tensor, sweeps: int | None) -> dict:
    output, calls = solve(data, sweeps)
    return {
        "checker": list(check_implementation(data, output)),
        "finite": bool(
            torch.isfinite(output[0]).all() and torch.isfinite(output[1]).all()
        ),
        "large_fallbacks": [shape for shape in calls if shape[-1] >= 512],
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


def paired(functions, pairs=24):
    names = tuple(functions)
    for function in functions.values():
        function()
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
        "median_paired_saving_ms": statistics.median(savings),
        "candidate_wins": sum(value > 0 for value in savings),
        "samples_ms": samples,
        "paired_savings_ms": savings,
    }


@torch.no_grad()
def main() -> None:
    digest = hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()
    if digest != EXPECTED_HASH:
        raise RuntimeError(f"source drift: {digest}")
    actual = matrix_for()
    capture = {}
    solve(actual, None, capture)
    local = capture["matrix"]
    local_symmetric = torch.tril(local) + torch.tril(local, diagonal=-1).mT
    baseline_local = ORIGINAL_EIGH(local)
    baseline_actual = validate(actual, None)
    screens = {}
    viable = []
    for sweeps in SWEEPS:
        vectors, values = jacobi8(local, sweeps)
        torch.cuda.synchronize()
        # torch.linalg.eigh consumes UPLO='L'; score the same represented
        # symmetric matrix rather than the harmless upper/lower GEMM skew.
        local_check = list(
            check_implementation(local_symmetric, (vectors, values))
        )
        trial = validate(actual, sweeps)
        safe = bool(
            trial["checker"][0]
            and trial["finite"]
            and trial["large_fallbacks"] == baseline_actual["large_fallbacks"]
        )
        screens[str(sweeps)] = {
            "local_checker": local_check,
            "max_value_delta": float((values - baseline_local[0]).abs().max()),
            "actual": trial,
            "safe": safe,
        }
        print(sweeps, screens[str(sweeps)], flush=True)
        if safe and local_check[0]:
            viable.append(sweeps)

    chosen = min(viable) if viable else None
    rows = []
    all_safe = chosen is not None
    baseline_by_rotation = {None: baseline_actual}
    if chosen is not None:
        for rotation in ROTATIONS:
            data = actual if rotation is None else matrix_for(rotation)
            if rotation not in baseline_by_rotation:
                baseline_by_rotation[rotation] = validate(data, None)
            baseline = baseline_by_rotation[rotation]
            trial = validate(data, chosen)
            safe = bool(
                (trial["checker"][0] or not baseline["checker"][0])
                and trial["finite"]
                and trial["large_fallbacks"] == baseline["large_fallbacks"]
            )
            rows.append(
                {"rotation": rotation, "safe": safe,
                 "baseline": baseline, "candidate": trial}
            )
            all_safe &= safe
            print("rotation", rotation, safe, baseline, trial, flush=True)
            if not safe:
                break

    isolated = paired(
        {
            "baseline": lambda: ORIGINAL_EIGH(local),
            "candidate": lambda: jacobi8(local, chosen),
        }
    ) if all_safe else None
    parent = paired(
        {
            "baseline": lambda: solve(actual, None)[0],
            "candidate": lambda: solve(actual, chosen)[0],
        }
    ) if all_safe else None
    result = {
        "experiment": "E945 dense512 n8 one-warp Jacobi",
        "submission_sha256": digest,
        "screens": screens,
        "chosen_sweeps": chosen,
        "rows": rows,
        "all_safe": all_safe,
        "isolated_timing": isolated,
        "parent_timing": parent,
        "decision": (
            "PROMOTE" if parent
            and parent["median_paired_saving_ms"] >= 0.10
            and parent["candidate_wins"] >= 20 else "NO_GO"
        ),
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
