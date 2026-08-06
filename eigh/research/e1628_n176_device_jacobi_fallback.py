"""E1628: remove n176's host guard with a per-matrix device Jacobi fallback."""

from __future__ import annotations

from contextlib import contextmanager
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import statistics

import torch

import reference
import submission as sub
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "1aef26cd4c7074b826dc190d4181ce929b6ec10f9e37edad1b9ad80f28957db1"
OUTPUT = ROOT / "results/e1628_n176_device_jacobi_fallback.json"
ORIGINAL = sub._e185_guarded_n176_eigh
SWEEPS = (6, 8, 10, 12)
ROTATIONS = (17, 5907, 99173, 20260703, 314159, 271828, 999)


SOURCE_TEMPLATE = r'''
#include <cuda_runtime.h>
extern "C" __global__ __launch_bounds__(256, 1)
void KERNEL_NAME(
    const float* __restrict__ diagonal,
    const float* __restrict__ off,
    float* __restrict__ vectors,
    float* __restrict__ values,
    float* __restrict__ q_workspace,
    int batch) {
  constexpr int N = 176;
  constexpr int PAIRS = N / 2;
  constexpr int SWEEPS = SWEEP_COUNT;
  const int matrix = blockIdx.x;
  const int tid = threadIdx.x;
  if (matrix >= batch) return;
  __shared__ int unsafe;
  __shared__ int order[N];
  __shared__ int next_order[N];
  __shared__ int sorted[N];
  __shared__ float cosine[PAIRS];
  __shared__ float sine[PAIRS];
  extern __shared__ float a[];
  const long long vector_base = (long long)matrix * N * N;
  const long long value_base = (long long)matrix * N;

  if (tid == 0) {
    bool safe = true;
    int run = 0, maximum_run = 0;
    float previous = values[value_base];
    float scale = fabsf(previous);
    safe = safe && isfinite(previous);
    #pragma unroll
    for (int index = 1; index < N; ++index) {
      const float current = values[value_base + index];
      const float gap = current - previous;
      safe = safe && isfinite(current) && gap >= 0.0f;
      scale = fmaxf(scale, fabsf(current));
      run = gap < 5.0e-3f ? run + 1 : 0;
      maximum_run = max(maximum_run, run);
      previous = current;
    }
    safe = safe && maximum_run <= 6 && scale >= 1.0e-8f && scale <= 1.0e8f;
    unsafe = !safe;
  }
  __syncthreads();
  if (!unsafe) return;

  for (int index = tid; index < N * N; index += blockDim.x) {
    const int row = index / N;
    const int column = index - row * N;
    float value = 0.0f;
    if (row == column) value = diagonal[value_base + row];
    else if (row + 1 == column) value = off[value_base + row];
    else if (column + 1 == row) value = off[value_base + column];
    a[index] = value;
    q_workspace[vector_base + index] = row == column ? 1.0f : 0.0f;
  }
  if (tid < N) order[tid] = tid;
  __syncthreads();

  #pragma unroll 1
  for (int sweep = 0; sweep < SWEEPS; ++sweep) {
    #pragma unroll 1
    for (int round = 0; round < N - 1; ++round) {
      if (tid < PAIRS) {
        const int p = order[tid];
        const int q = order[N - 1 - tid];
        const float app = a[p * N + p];
        const float aqq = a[q * N + q];
        const float apq = 0.5f * (a[p * N + q] + a[q * N + p]);
        float c = 1.0f, s = 0.0f;
        if (apq != 0.0f && isfinite(apq)) {
          const float tau = (aqq - app) / (2.0f * apq);
          const float t = copysignf(1.0f, tau)
              / (fabsf(tau) + sqrtf(1.0f + tau * tau));
          c = rsqrtf(1.0f + t * t);
          s = t * c;
        }
        cosine[tid] = c;
        sine[tid] = s;
      }
      __syncthreads();

      // Right action A <- A G.  Every (row,pair) owns two unique cells.
      for (int index = tid; index < N * PAIRS; index += blockDim.x) {
        const int row = index / PAIRS;
        const int pair = index - row * PAIRS;
        const int p = order[pair];
        const int q = order[N - 1 - pair];
        const float c = cosine[pair], s = sine[pair];
        const float x = a[row * N + p], y = a[row * N + q];
        a[row * N + p] = fmaf(-s, y, c * x);
        a[row * N + q] = fmaf( s, x, c * y);
      }
      __syncthreads();

      // Left action A <- G^T A and eigenvector accumulation Q <- Q G.
      for (int index = tid; index < N * PAIRS; index += blockDim.x) {
        const int column = index / PAIRS;
        const int pair = index - column * PAIRS;
        const int p = order[pair];
        const int q = order[N - 1 - pair];
        const float c = cosine[pair], s = sine[pair];
        float x = a[p * N + column], y = a[q * N + column];
        a[p * N + column] = fmaf(-s, y, c * x);
        a[q * N + column] = fmaf( s, x, c * y);
        x = q_workspace[vector_base + (long long)column * N + p];
        y = q_workspace[vector_base + (long long)column * N + q];
        q_workspace[vector_base + (long long)column * N + p] = fmaf(-s, y, c * x);
        q_workspace[vector_base + (long long)column * N + q] = fmaf( s, x, c * y);
      }
      __syncthreads();

      if (tid < N) {
        if (tid == 0) next_order[tid] = order[tid];
        else if (tid == 1) next_order[tid] = order[N - 1];
        else next_order[tid] = order[tid - 1];
      }
      __syncthreads();
      if (tid < N) order[tid] = next_order[tid];
      __syncthreads();
    }
  }

  if (tid == 0) {
    for (int index = 0; index < N; ++index) sorted[index] = index;
    for (int index = 1; index < N; ++index) {
      const int item = sorted[index];
      const float value = a[item * N + item];
      int position = index;
      while (position > 0 && a[sorted[position - 1] * N + sorted[position - 1]] > value) {
        sorted[position] = sorted[position - 1];
        --position;
      }
      sorted[position] = item;
    }
  }
  __syncthreads();
  if (tid < N) values[value_base + tid] = a[sorted[tid] * N + sorted[tid]];
  for (int index = tid; index < N * N; index += blockDim.x) {
    const int row = index / N;
    const int column = index - row * N;
    vectors[vector_base + index] =
        q_workspace[vector_base + (long long)row * N + sorted[column]];
  }
}
'''


@lru_cache(maxsize=None)
def jacobi_kernel(sweeps):
    name = f"e1628_n176_device_jacobi_s{sweeps}"
    source = SOURCE_TEMPLATE.replace("KERNEL_NAME", name).replace("SWEEP_COUNT", str(sweeps))
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source, name), name)


@torch.no_grad()
def device_guarded(data, sweeps):
    batch = data.shape[0]
    vectors = torch.empty_like(data); values = torch.empty(data.shape[:-1], device=data.device)
    saved = torch.empty_like(data); diagonal = torch.empty_like(values); off = torch.empty_like(values)
    timers = torch.empty((batch, 5), device=data.device, dtype=torch.int64)
    sub._e185_reduce176_block4_kernel().launch(
        (batch, 1, 1), (768, 1, 1), (data, saved, diagonal, off, timers),
        shared_mem=sub._E185_N176_BLOCK4_SHARED_BYTES,
    )
    sub._e148_solve176_kernel(23, parallel_mgs=True).launch(
        (batch * 2, 1, 1), (256, 1, 1),
        (saved, diagonal, off, vectors, values, timers),
        shared_mem=sub._E148_SOLVE176_SHARED_BYTES,
    )
    workspace = torch.empty_like(vectors)
    jacobi_kernel(sweeps).launch(
        (batch, 1, 1), (256, 1, 1),
        (diagonal, off, vectors, values, workspace, batch), shared_mem=176 * 176 * 4,
    )
    return sub._tensor_wy_backtransform_saved_(vectors, saved), values


@contextmanager
def patched(sweeps):
    sub._e185_guarded_n176_eigh = ORIGINAL if sweeps is None else lambda data: device_guarded(data, sweeps)
    try: yield
    finally: sub._e185_guarded_n176_eigh = ORIGINAL


@torch.no_grad()
def parent(data, sweeps):
    with patched(sweeps): return sub.custom_kernel(data)


def elapsed(data, sweeps):
    clear_l2_cache(); begin, end = torch.cuda.Event(True), torch.cuda.Event(True)
    begin.record(); output = parent(data, sweeps); end.record(); end.synchronize()
    value = float(begin.elapsed_time(end)); del output; return value


def paired(data, sweeps, pairs=80):
    for selected in (None, sweeps): parent(data, selected)
    torch.cuda.synchronize(); samples = {"production": [], "candidate": []}; savings = []
    for index in range(pairs):
        sequence = (None, sweeps) if index % 2 == 0 else (sweeps, None); row = {}
        for selected in sequence:
            label = "production" if selected is None else "candidate"
            row[label] = elapsed(data, selected); samples[label].append(row[label])
        savings.append(row["production"] - row["candidate"])
    return {"medians_ms": {name: statistics.median(values) for name, values in samples.items()},
            "paired_saving_median_ms": statistics.median(savings),
            "wins": sum(value > 0 for value in savings), "pairs": pairs}


def stress_specs():
    common = (("dense", 2), ("dense", 4), ("spectrum", 4), ("psd", 2),
              ("rankdef", 0), ("nearrank", 0), ("repeated", 0), ("clustered", 0),
              ("diagonal", 2), ("band", 0), ("rowscale", 0), ("mixed", 2))
    specs = [(case, cond, 217000 + index) for index, (case, cond) in enumerate(common)]
    for index, case in enumerate(sorted(reference._LAPACK_CASE_TYPES)):
        specs.append((case, 0, 317000 + index))
    return specs


@torch.no_grad()
def main():
    digest = hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()
    if digest != EXPECTED: raise RuntimeError(digest)
    public = generate_input(40, 176, 1, benchmark_input_seed(423011), "dense")
    baseline = parent(public, None); result = {"experiment": "E1628 n176 device Jacobi fallback",
        "submission_sha256": digest, "public": {}, "stress": {}}
    for sweeps in SWEEPS:
        output = parent(public, sweeps)
        result["public"][str(sweeps)] = {
            "checker": list(check_implementation(public, output)),
            "vectors_bitwise": bool(torch.equal(baseline[0], output[0])),
            "values_bitwise": bool(torch.equal(baseline[1], output[1])),
            "timing": paired(public, sweeps),
        }
        print("public", sweeps, result["public"][str(sweeps)], flush=True); del output
    for sweeps in SWEEPS:
        rows = []
        for case, cond, seed in stress_specs():
            data = generate_input(8, 176, cond, benchmark_input_seed(seed), case)
            output = parent(data, sweeps); row = {"case": case, "cond": cond, "seed": seed,
                "checker": list(check_implementation(data, output)),
                "finite": bool(torch.isfinite(output[0]).all() and torch.isfinite(output[1]).all())}
            rows.append(row)
            if not row["checker"][0]: print("FAIL", sweeps, row, flush=True)
            del data, output
        result["stress"][str(sweeps)] = rows
        print("stress", sweeps, sum(row["checker"][0] for row in rows), "/", len(rows), flush=True)
    eligible = [sweeps for sweeps in SWEEPS if result["public"][str(sweeps)]["checker"][0]
                and result["public"][str(sweeps)]["timing"]["paired_saving_median_ms"] >= 0.025
                and all(row["checker"][0] and row["finite"] for row in result["stress"][str(sweeps)])]
    result["selected"] = min(eligible, default=None); result["rotations"] = []
    if result["selected"] is not None:
        sweeps = result["selected"]
        for rotation in ROTATIONS:
            seed = _combine(423011, rotation)
            data = generate_input(40, 176, 1, benchmark_input_seed(seed), "dense")
            output = parent(data, sweeps); row = {"rotation": rotation, "checker": list(check_implementation(data, output))}
            result["rotations"].append(row); print("rotation", row, flush=True); del data, output
    result["decision"] = "PROMOTE" if result["selected"] is not None and len(result["rotations"]) == len(ROTATIONS) and all(row["checker"][0] for row in result["rotations"]) else "NO_GO"
    result["submission_modified"] = False; OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(result["decision"], OUTPUT, flush=True)


if __name__ == "__main__": main()
