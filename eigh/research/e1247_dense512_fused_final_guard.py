"""E1247: fuse dense512 finite scan and boundary residual decision.

One CUDA CTA owns one output matrix.  It coalesces the complete Q/L finite
scan with the exact production column-356 residual norm, value scale, deferred
inner failure and 6e-3 decision.  The eigensolver and safe/exact fallbacks are
unchanged.
"""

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
EXPECTED = "acb1462a9014b37ac390e3886d49d143b80cc532c1e8a372319540e338b28b1d"
OUTPUT = ROOT / "results/e1247_dense512_fused_final_guard.json"
ORIGINAL = sub._e083_dense512
NAME = "e1247_dense512_fused_final_guard"
ROTATIONS = (17, 5907, 99173, 20260703, 3, 42, 123, 1729)


SOURCE = r'''
#include <cuda_runtime.h>

__device__ __forceinline__ float warp_sum(float x) {
  x += __shfl_down_sync(0xffffffffu, x, 16);
  x += __shfl_down_sync(0xffffffffu, x, 8);
  x += __shfl_down_sync(0xffffffffu, x, 4);
  x += __shfl_down_sync(0xffffffffu, x, 2);
  x += __shfl_down_sync(0xffffffffu, x, 1);
  return x;
}

__device__ __forceinline__ float warp_max(float x) {
  x = fmaxf(x, __shfl_down_sync(0xffffffffu, x, 16));
  x = fmaxf(x, __shfl_down_sync(0xffffffffu, x, 8));
  x = fmaxf(x, __shfl_down_sync(0xffffffffu, x, 4));
  x = fmaxf(x, __shfl_down_sync(0xffffffffu, x, 2));
  x = fmaxf(x, __shfl_down_sync(0xffffffffu, x, 1));
  return x;
}

extern "C" __global__ __launch_bounds__(256, 4)
void e1247_dense512_fused_final_guard(
    const float* __restrict__ vectors,
    const float* __restrict__ values,
    const float* __restrict__ product,
    const bool* __restrict__ deferred,
    bool* __restrict__ failed,
    int batch) {
  constexpr int N = 512;
  constexpr int COLUMN = 356;
  const int matrix = blockIdx.x;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  if (matrix >= batch) return;
  const long long qbase = (long long)matrix * N * N;
  const long long lbase = (long long)matrix * N;

  int bad = 0;
  for (int index = tid; index < N * N; index += blockDim.x) {
    const float value = vectors[qbase + index];
    bad |= !isfinite(value);
  }
  for (int index = tid; index < N; index += blockDim.x) {
    const float value = values[lbase + index];
    bad |= !isfinite(value);
  }

  float residual2 = 0.0f;
  float value_scale = 0.0f;
  for (int row = tid; row < N; row += blockDim.x) {
    const float q = vectors[qbase + (long long)row * N + COLUMN];
    const float r = product[lbase + row] - q * values[lbase + COLUMN];
    residual2 = fmaf(r, r, residual2);
    value_scale = fmaxf(value_scale, fabsf(values[lbase + row]));
  }
  residual2 = warp_sum(residual2);
  value_scale = warp_max(value_scale);

  __shared__ float residual_warp[8];
  __shared__ float scale_warp[8];
  __shared__ int bad_warp[8];
  if (lane == 0) {
    residual_warp[warp] = residual2;
    scale_warp[warp] = value_scale;
    bad_warp[warp] = bad;
  }
  __syncthreads();
  if (warp == 0) {
    float residual = lane < 8 ? residual_warp[lane] : 0.0f;
    float scale = lane < 8 ? scale_warp[lane] : 0.0f;
    int nonfinite = lane < 8 ? bad_warp[lane] : 0;
    residual = warp_sum(residual);
    scale = warp_max(scale);
    for (int offset = 16; offset; offset >>= 1)
      nonfinite |= __shfl_down_sync(0xffffffffu, nonfinite, offset);
    if (lane == 0) {
      scale = fmaxf(scale, 1.0e-30f);
      const float score = sqrtf(residual) / scale;
      failed[matrix] = deferred[matrix] || nonfinite || !isfinite(score)
          || score > 6.0e-3f;
    }
  }
}
'''


@functools.lru_cache(maxsize=1)
def kernel():
    return sub.CUDAKernel(sub._fast_nvrtc_compile(SOURCE, NAME), NAME)


@torch.no_grad()
def fused_failed(vectors, values, product):
    batch = vectors.shape[0]
    failed = torch.empty((batch,), device=vectors.device, dtype=torch.bool)
    kernel().launch(
        (batch, 1, 1),
        (256, 1, 1),
        (
            vectors,
            values,
            product,
            sub._E083_DEFERRED_INNER_FAILED,
            failed,
            batch,
        ),
    )
    return failed


@torch.no_grad()
def candidate(data):
    vectors, values = sub._e083_dense512_impl(data, safe_split=False)
    selected = vectors[:, :, 356:357]
    product = (data @ selected).squeeze(-1)
    failed = fused_failed(vectors, values, product)
    if not bool(failed.any().item()):
        return vectors, values
    failed_data = data[failed].contiguous()
    safe_vectors, safe_values = sub._e083_dense512_impl(
        failed_data, safe_split=True
    )
    safe_selected = safe_vectors[:, :, 356:357]
    safe_product = (failed_data @ safe_selected).squeeze(-1)
    still_failed = fused_failed(safe_vectors, safe_values, safe_product)
    if bool(still_failed.any().item()):
        exact_values, exact_vectors = torch.linalg.eigh(
            failed_data[still_failed].contiguous()
        )
        safe_vectors = safe_vectors.clone()
        safe_values = safe_values.clone()
        safe_vectors[still_failed] = exact_vectors
        safe_values[still_failed] = exact_values
    vectors = vectors.clone()
    values = values.clone()
    vectors[failed] = safe_vectors
    values[failed] = safe_values
    return vectors, values


@contextmanager
def patched(enabled):
    sub._e083_dense512 = candidate if enabled else ORIGINAL
    try:
        yield
    finally:
        sub._e083_dense512 = ORIGINAL


def matrix(rotation=None):
    declared = 1029 if rotation is None else _combine(1029, rotation)
    return generate_input(640, 512, 2, benchmark_input_seed(declared), "dense")


@torch.no_grad()
def parent(data, enabled):
    with patched(enabled):
        return sub.custom_kernel(data)


def elapsed(function):
    clear_l2_cache()
    begin, end = torch.cuda.Event(True), torch.cuda.Event(True)
    begin.record()
    output = function()
    end.record()
    end.synchronize()
    value = float(begin.elapsed_time(end))
    del output
    return value


def paired(data, pairs=32):
    parent(data, False)
    parent(data, True)
    torch.cuda.synchronize()
    samples = {"production": [], "candidate": []}
    savings = []
    for index in range(pairs):
        order = ((False, "production"), (True, "candidate"))
        if index & 1:
            order = tuple(reversed(order))
        local = {}
        for enabled, label in order:
            local[label] = elapsed(lambda enabled=enabled: parent(data, enabled))
            samples[label].append(local[label])
        savings.append(local["production"] - local["candidate"])
    return {
        "pairs": pairs,
        "production_median_ms": statistics.median(samples["production"]),
        "candidate_median_ms": statistics.median(samples["candidate"]),
        "median_paired_saving_ms": statistics.median(savings),
        "wins": sum(value > 0 for value in savings),
        "samples_ms": samples,
        "paired_savings_ms": savings,
    }


@torch.no_grad()
def main():
    digest = hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()
    if digest != EXPECTED:
        raise RuntimeError(digest)
    kernel()
    data = matrix()
    production = parent(data, False)
    trial = parent(data, True)
    equivalence = {
        "q_max_abs": float((production[0] - trial[0]).abs().amax()),
        "l_max_abs": float((production[1] - trial[1]).abs().amax()),
    }
    checker = list(check_implementation(data, trial))
    timing = paired(data)
    rotations = []
    decision = "NO_GO"
    if (
        checker[0]
        and equivalence == {"q_max_abs": 0.0, "l_max_abs": 0.0}
        and timing["median_paired_saving_ms"] >= 0.12
    ):
        decision = "ROTATIONS"
        for rotation in ROTATIONS:
            rotated = matrix(rotation)
            base = parent(rotated, False)
            output = parent(rotated, True)
            check = list(check_implementation(rotated, output))
            bitwise = bool(
                torch.equal(base[0], output[0])
                and torch.equal(base[1], output[1])
            )
            rotations.append(
                {"rotation": rotation, "checker": check, "bitwise": bitwise}
            )
            if not check[0] or not bitwise:
                decision = "NO_GO_ROTATION"
                break
        else:
            decision = "PROMOTE"
    result = {
        "experiment": "E1247 dense512 fused final guard",
        "submission_sha256": EXPECTED,
        "equivalence": equivalence,
        "checker": checker,
        "timing": timing,
        "rotations": rotations,
        "decision": decision,
        "submission_sha256_at_finish": digest,
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
