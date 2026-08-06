"""E1629: magnitude-safe input normalization around E1628's device fallback."""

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
from research.e1628_n176_device_jacobi_fallback import jacobi_kernel
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "1aef26cd4c7074b826dc190d4181ce929b6ec10f9e37edad1b9ad80f28957db1"
OUTPUT = ROOT / "results/e1629_n176_scaled_device_fallback.json"
ORIGINAL = sub._e185_guarded_n176_eigh
SWEEPS = 8
ROTATIONS = (17, 5907, 99173, 20260703, 314159, 271828, 999)
SCALE_NAME = "e1629_n176_conditional_scale"
SCALE_SOURCE = r'''
#include <cuda_runtime.h>
extern "C" __global__ __launch_bounds__(256, 2)
void e1629_n176_conditional_scale(
    const float* __restrict__ input,
    float* __restrict__ output,
    float* __restrict__ scales,
    int batch) {
  constexpr int N = 176;
  const int matrix = blockIdx.x;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  if (matrix >= batch) return;
  const long long base = (long long)matrix * N * N;
  float maximum = 0.0f;
  for (int index = tid; index < N * N; index += blockDim.x)
    maximum = fmaxf(maximum, fabsf(input[base + index]));
  #pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1)
    maximum = fmaxf(maximum, __shfl_down_sync(0xffffffffu, maximum, offset));
  __shared__ float warp_maximum[8];
  __shared__ float scale;
  if (lane == 0) warp_maximum[warp] = maximum;
  __syncthreads();
  if (warp == 0) {
    maximum = lane < 8 ? warp_maximum[lane] : 0.0f;
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
      maximum = fmaxf(maximum, __shfl_down_sync(0xffffffffu, maximum, offset));
    if (lane == 0) {
      scale = maximum > 0.0f && (maximum < 1.0e-4f || maximum > 1.0e4f)
          ? maximum : 1.0f;
      scales[matrix] = scale;
    }
  }
  __syncthreads();
  const float inverse = 1.0f / scale;
  for (int index = tid; index < N * N; index += blockDim.x)
    output[base + index] = input[base + index] * inverse;
}
'''


@lru_cache(maxsize=1)
def scale_kernel():
    return sub.CUDAKernel(sub._fast_nvrtc_compile(SCALE_SOURCE, SCALE_NAME), SCALE_NAME)


@torch.no_grad()
def device_guarded(data):
    batch = data.shape[0]
    scaled = torch.empty_like(data); scales = torch.empty((batch,), device=data.device)
    scale_kernel().launch((batch, 1, 1), (256, 1, 1), (data, scaled, scales, batch))
    vectors = torch.empty_like(data); values = torch.empty(data.shape[:-1], device=data.device)
    saved = torch.empty_like(data); diagonal = torch.empty_like(values); off = torch.empty_like(values)
    timers = torch.empty((batch, 5), device=data.device, dtype=torch.int64)
    sub._e185_reduce176_block4_kernel().launch(
        (batch, 1, 1), (768, 1, 1), (scaled, saved, diagonal, off, timers),
        shared_mem=sub._E185_N176_BLOCK4_SHARED_BYTES,
    )
    sub._e148_solve176_kernel(23, parallel_mgs=True).launch(
        (batch * 2, 1, 1), (256, 1, 1),
        (saved, diagonal, off, vectors, values, timers), shared_mem=sub._E148_SOLVE176_SHARED_BYTES,
    )
    workspace = torch.empty_like(vectors)
    jacobi_kernel(SWEEPS).launch(
        (batch, 1, 1), (256, 1, 1),
        (diagonal, off, vectors, values, workspace, batch), shared_mem=176 * 176 * 4,
    )
    values.mul_(scales[:, None])
    return sub._tensor_wy_backtransform_saved_(vectors, saved), values


@contextmanager
def patched(enabled):
    sub._e185_guarded_n176_eigh = device_guarded if enabled else ORIGINAL
    try: yield
    finally: sub._e185_guarded_n176_eigh = ORIGINAL


@torch.no_grad()
def parent(data, enabled):
    with patched(enabled): return sub.custom_kernel(data)


def elapsed(data, enabled):
    clear_l2_cache(); begin, end = torch.cuda.Event(True), torch.cuda.Event(True)
    begin.record(); output = parent(data, enabled); end.record(); end.synchronize()
    value = float(begin.elapsed_time(end)); del output; return value


def paired(data, pairs=100):
    for enabled in (False, True): parent(data, enabled)
    torch.cuda.synchronize(); samples = {"production": [], "candidate": []}; savings = []
    for index in range(pairs):
        sequence = (False, True) if index % 2 == 0 else (True, False); row = {}
        for enabled in sequence:
            label = "candidate" if enabled else "production"
            row[label] = elapsed(data, enabled); samples[label].append(row[label])
        savings.append(row["production"] - row["candidate"])
    return {"medians_ms": {name: statistics.median(values) for name, values in samples.items()},
            "paired_saving_median_ms": statistics.median(savings),
            "wins": sum(value > 0 for value in savings), "pairs": pairs}


def specs():
    common = (("dense", 2), ("dense", 4), ("spectrum", 4), ("psd", 2),
              ("rankdef", 0), ("nearrank", 0), ("repeated", 0), ("clustered", 0),
              ("diagonal", 2), ("band", 0), ("rowscale", 0), ("mixed", 2))
    rows = [(case, cond, 217000 + index) for index, (case, cond) in enumerate(common)]
    rows += [(case, 0, 317000 + index) for index, case in enumerate(sorted(reference._LAPACK_CASE_TYPES))]
    return rows


@torch.no_grad()
def main():
    digest = hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()
    if digest != EXPECTED: raise RuntimeError(digest)
    public = generate_input(40, 176, 1, benchmark_input_seed(423011), "dense")
    baseline = parent(public, False); candidate = parent(public, True)
    result = {"experiment": "E1629 scaled n176 device fallback", "submission_sha256": digest,
              "public": {"checker": list(check_implementation(public, candidate)),
                         "vectors_bitwise": bool(torch.equal(baseline[0], candidate[0])),
                         "values_bitwise": bool(torch.equal(baseline[1], candidate[1])),
                         "timing": paired(public)}, "stress": [], "rotations": []}
    print("public", result["public"], flush=True)
    for case, cond, seed in specs():
        data = generate_input(8, 176, cond, benchmark_input_seed(seed), case); output = parent(data, True)
        row = {"case": case, "cond": cond, "seed": seed, "checker": list(check_implementation(data, output)),
               "finite": bool(torch.isfinite(output[0]).all() and torch.isfinite(output[1]).all())}
        result["stress"].append(row); print("stress", row, flush=True); del data, output
    if result["public"]["checker"][0] and result["public"]["timing"]["paired_saving_median_ms"] >= 0.015 and all(row["checker"][0] and row["finite"] for row in result["stress"]):
        for rotation in ROTATIONS:
            seed = _combine(423011, rotation); data = generate_input(40, 176, 1, benchmark_input_seed(seed), "dense")
            output = parent(data, True); row = {"rotation": rotation, "checker": list(check_implementation(data, output))}
            result["rotations"].append(row); print("rotation", row, flush=True); del data, output
    result["decision"] = "PROMOTE" if len(result["rotations"]) == len(ROTATIONS) and all(row["checker"][0] for row in result["rotations"]) else "NO_GO"
    result["submission_modified"] = False; OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(result["decision"], OUTPUT, flush=True)


if __name__ == "__main__": main()
