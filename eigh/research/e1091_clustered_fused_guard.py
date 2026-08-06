"""E1091: fuse the clustered two-column residual certificate in CUDA."""

from __future__ import annotations

from contextlib import contextmanager
import functools
import hashlib
import inspect
import json
from pathlib import Path
import statistics

import torch

import submission as sub
from reference import check_implementation
from research.e1080_clustered_active_qr_high import matrix
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "8ea84fc359fde12b0402ad75d11f39bb50bc1eec4d0f9936e8bbf2870f3d79fe"
OUTPUT = ROOT / "results/e1091_clustered_fused_guard.json"
ORIGINAL = sub._clustered512_eigh_qr
NAME = "e1091_clustered_boundary2_guard"


SOURCE = rf'''
#include <cuda_runtime.h>

static __device__ __forceinline__ float warp_sum(float value) {{
  #pragma unroll
  for (int offset = 16; offset; offset >>= 1)
    value += __shfl_down_sync(0xffffffffu, value, offset);
  return value;
}}

static __device__ __forceinline__ float warp_max(float value) {{
  #pragma unroll
  for (int offset = 16; offset; offset >>= 1)
    value = fmaxf(value, __shfl_down_sync(0xffffffffu, value, offset));
  return value;
}}

extern "C" __global__ __launch_bounds__(512, 1)
void {NAME}(
    const float* __restrict__ matrix,
    const float* __restrict__ vectors,
    const float* __restrict__ values,
    bool* __restrict__ risk,
    int* __restrict__ any_risk,
    float* __restrict__ scores,
    int batch) {{
  constexpr int N = 512;
  constexpr int WARPS = 16;
  constexpr int C0 = 169;
  constexpr int C1 = 170;
  const int matrix_id = blockIdx.x;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  if (matrix_id >= batch) return;
  const long long base = (long long)matrix_id * N * N;
  __shared__ float q0[N];
  __shared__ float q1[N];
  __shared__ float residual0[WARPS];
  __shared__ float residual1[WARPS];
  __shared__ float scale_partial[WARPS];
  q0[tid] = vectors[base + (long long)tid * N + C0];
  q1[tid] = vectors[base + (long long)tid * N + C1];
  __syncthreads();

  float l1_0 = 0.0f;
  float l1_1 = 0.0f;
  float scale_max = 0.0f;
  for (int row = warp; row < N; row += WARPS) {{
    float dot0 = 0.0f;
    float dot1 = 0.0f;
    float row_l1 = 0.0f;
    #pragma unroll
    for (int item = 0; item < N / 32; ++item) {{
      const int column = item * 32 + lane;
      const float a = matrix[base + (long long)row * N + column];
      dot0 = fmaf(a, q0[column], dot0);
      dot1 = fmaf(a, q1[column], dot1);
      if ((row & 31) == 0) row_l1 += fabsf(a);
    }}
    dot0 = warp_sum(dot0);
    dot1 = warp_sum(dot1);
    if ((row & 31) == 0) row_l1 = warp_sum(row_l1);
    if (lane == 0) {{
      const float lambda0 = values[matrix_id * N + C0];
      const float lambda1 = values[matrix_id * N + C1];
      l1_0 += fabsf(dot0 - q0[row] * lambda0);
      l1_1 += fabsf(dot1 - q1[row] * lambda1);
      if ((row & 31) == 0) scale_max = fmaxf(scale_max, row_l1);
    }}
  }}
  if (lane == 0) {{
    residual0[warp] = l1_0;
    residual1[warp] = l1_1;
    scale_partial[warp] = scale_max;
  }}
  __syncthreads();
  if (warp == 0) {{
    float r0 = lane < WARPS ? residual0[lane] : 0.0f;
    float r1 = lane < WARPS ? residual1[lane] : 0.0f;
    float scale = lane < WARPS ? scale_partial[lane] : 0.0f;
    r0 = warp_sum(r0);
    r1 = warp_sum(r1);
    scale = warp_max(scale);
    if (lane == 0) {{
      const float score = fmaxf(r0, r1) / fmaxf(scale, 1.0e-30f);
      const float threshold =
          0.975f * 200.0f * N * 1.1920928955078125e-7f;
      const bool bad = !isfinite(score) || score > threshold;
      risk[matrix_id] = bad;
      scores[matrix_id] = score;
      if (bad) atomicExch(any_risk, 1);
    }}
  }}
}}
'''


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


@functools.cache
def kernel():
    return sub.CUDAKernel(sub._fast_nvrtc_compile(SOURCE, NAME), NAME)


@torch.no_grad()
def fused_guard(data, vectors, values, *, return_state=False):
    batch = data.shape[0]
    risk = torch.empty((batch,), device=data.device, dtype=torch.bool)
    scores = torch.empty((batch,), device=data.device)
    any_risk = torch.zeros((1,), device=data.device, dtype=torch.int32)
    kernel().launch(
        (batch, 1, 1), (512, 1, 1),
        (data, vectors, values, risk, any_risk, scores, batch),
    )
    bad = bool(any_risk.item())
    indices = torch.nonzero(risk, as_tuple=False).flatten() if bad else None
    if return_state:
        return indices, risk, scores
    return indices


def build():
    source = inspect.getsource(ORIGINAL).replace(
        "def _clustered512_eigh_qr (", "def e1091_clustered (", 1
    )
    begin = source.index("    boundary_vectors =")
    end = source.index("    torch .set_float32_matmul_precision (previous )", begin)
    guard = source[begin:end]
    exact_begin = guard.index("    if indices .numel ():")
    exact = guard[exact_begin:].replace(
        "    if indices .numel ():", "    if indices is not None:", 1
    )
    replacement = "    indices =fused_guard (data ,vectors ,values )\n" + exact
    namespace = dict(sub.__dict__)
    namespace["fused_guard"] = fused_guard
    exec(compile(source[:begin] + replacement + source[end:], __file__, "exec"), namespace)
    return namespace["e1091_clustered"]


CANDIDATE = build()


@contextmanager
def patched(enabled):
    sub._clustered512_eigh_qr = CANDIDATE if enabled else ORIGINAL
    try:
        yield
    finally:
        sub._clustered512_eigh_qr = ORIGINAL


@torch.no_grad()
def parent(data, enabled):
    with patched(enabled):
        return sub.custom_kernel(data)


def elapsed(function):
    clear_l2_cache(); begin, end = torch.cuda.Event(True), torch.cuda.Event(True)
    begin.record(); output = function(); end.record(); end.synchronize()
    value = float(begin.elapsed_time(end)); del output
    return value


def paired(data, pairs=24):
    for enabled in (False, True, True, False):
        output = parent(data, enabled); del output
    torch.cuda.synchronize()
    base, trial, savings = [], [], []
    for index in range(pairs):
        order = (False, True) if not index & 1 else (True, False)
        row = {enabled: elapsed(lambda enabled=enabled: parent(data, enabled)) for enabled in order}
        base.append(row[False]); trial.append(row[True]); savings.append(row[False] - row[True])
    return {
        "base_median_ms": statistics.median(base),
        "candidate_median_ms": statistics.median(trial),
        "paired_saving_median_ms": statistics.median(savings),
        "wins": sum(value > 0 for value in savings),
        "pairs": pairs,
        "base_samples_ms": base,
        "candidate_samples_ms": trial,
        "paired_savings_ms": savings,
    }


@torch.no_grad()
def main():
    if digest() != EXPECTED:
        raise RuntimeError(digest())
    data = matrix()
    output = parent(data, True)
    checker = list(check_implementation(data, output)); del output
    timing = paired(data) if checker[0] else None
    result = {
        "experiment": "E1091 clustered fused boundary guard",
        "submission_sha256": EXPECTED,
        "checker": checker,
        "timing": timing,
        "submission_sha256_at_finish": digest(),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
