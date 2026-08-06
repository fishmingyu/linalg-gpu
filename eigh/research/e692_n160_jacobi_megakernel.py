"""E692: resident cyclic-Jacobi megakernel for the dense512 n160 leaves."""

from __future__ import annotations

import contextlib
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
EXPECTED_HASH = "4dc2a908b7d55e96a233c72fc714db4acdf4db8cbe240698d4860319f691cae7"
ORIGINAL = sub._e107_eigh160
N = 160
THREADS = 512
SHARED_BYTES = (2 * N * N + 4 * THREADS + 4 * N + 256) * 4

SOURCE = r'''
#include <cuda_runtime.h>

constexpr int N = 160;
constexpr int NN = N * N;
constexpr int PAIRS = N / 2;

extern "C" __global__ __launch_bounds__(512, 1)
void e692_n160_cyclic_jacobi(
    const float* __restrict__ input,
    float* __restrict__ vectors,
    float* __restrict__ values,
    int batch,
    int max_sweeps,
    float tolerance) {
  const int matrix_id = blockIdx.x;
  const int tid = threadIdx.x;
  if (matrix_id >= batch) return;

  extern __shared__ __align__(16) unsigned char storage[];
  float* a = reinterpret_cast<float*>(storage);
  float* q = a + NN;
  float* cosine = q + NN;
  float* sine = cosine + PAIRS;
  float* reduce_off = sine + PAIRS;
  float* reduce_scale = reduce_off + blockDim.x;
  float* sorted = reduce_scale + blockDim.x;
  int* permutation = reinterpret_cast<int*>(sorted + N);
  int* converged = permutation + N;

  const float* source = input + (long long)matrix_id * NN;
  for (int linear = tid; linear < NN; linear += blockDim.x) {
    const int row = linear / N;
    const int column = linear - row * N;
    a[linear] = source[linear];
    q[linear] = row == column ? 1.0f : 0.0f;
  }
  __syncthreads();

  for (int sweep = 0; sweep < max_sweeps; ++sweep) {
    for (int round_id = 0; round_id < N - 1; ++round_id) {
      if (tid < PAIRS) {
        const int p = tid == 0 ? round_id : (round_id + tid) % (N - 1);
        const int r = tid == 0 ? N - 1 :
            (round_id - tid + (N - 1)) % (N - 1);
        const float app = a[p * N + p];
        const float arr = a[r * N + r];
        const float apr = 0.5f * (a[p * N + r] + a[r * N + p]);
        float tangent = 0.0f;
        if (fabsf(apr) > 1.0e-30f) {
          const float tau = (arr - app) / (2.0f * apr);
          const float sign = tau >= 0.0f ? 1.0f : -1.0f;
          tangent = sign / (fabsf(tau) + sqrtf(1.0f + tau * tau));
        }
        const float c = rsqrtf(1.0f + tangent * tangent);
        cosine[tid] = c;
        sine[tid] = tangent * c;
      }
      __syncthreads();

      // Left transform J^T A.  One task owns both rows of one pair, so no
      // writer can clobber a value needed by another task in this phase.
      for (int task = tid; task < PAIRS * N; task += blockDim.x) {
        const int pair = task % PAIRS;
        const int column = task / PAIRS;
        const int p = pair == 0 ? round_id : (round_id + pair) % (N - 1);
        const int r = pair == 0 ? N - 1 :
            (round_id - pair + (N - 1)) % (N - 1);
        const float c = cosine[pair];
        const float s = sine[pair];
        const float ap = a[p * N + column];
        const float ar = a[r * N + column];
        a[p * N + column] = c * ap - s * ar;
        a[r * N + column] = s * ap + c * ar;
      }
      __syncthreads();

      // Right transform A J and accumulate Q J.  Pair ownership is again
      // disjoint; both old columns are loaded before either is overwritten.
      for (int task = tid; task < 2 * PAIRS * N; task += blockDim.x) {
        const bool update_q = task >= PAIRS * N;
        const int local = task - (update_q ? PAIRS * N : 0);
        const int pair = local % PAIRS;
        const int row = local / PAIRS;
        const int p = pair == 0 ? round_id : (round_id + pair) % (N - 1);
        const int r = pair == 0 ? N - 1 :
            (round_id - pair + (N - 1)) % (N - 1);
        const float c = cosine[pair];
        const float s = sine[pair];
        float* target = update_q ? q : a;
        const float xp = target[row * N + p];
        const float xr = target[row * N + r];
        target[row * N + p] = c * xp - s * xr;
        target[row * N + r] = s * xp + c * xr;
      }
      __syncthreads();
    }

    if (sweep >= 3) {
      float local_off = 0.0f;
      float local_scale = 0.0f;
      for (int linear = tid; linear < NN; linear += blockDim.x) {
        const int row = linear / N;
        const int column = linear - row * N;
        const float magnitude = fabsf(a[linear]);
        local_scale = fmaxf(local_scale, magnitude);
        if (row != column) local_off = fmaxf(local_off, magnitude);
      }
      #pragma unroll
      for (int delta = 16; delta > 0; delta >>= 1) {
        local_off = fmaxf(local_off,
            __shfl_down_sync(0xffffffff, local_off, delta));
        local_scale = fmaxf(local_scale,
            __shfl_down_sync(0xffffffff, local_scale, delta));
      }
      if ((tid & 31) == 0) {
        reduce_off[tid >> 5] = local_off;
        reduce_scale[tid >> 5] = local_scale;
      }
      __syncthreads();
      if (tid < 32) {
        float block_off = tid < 16 ? reduce_off[tid] : 0.0f;
        float block_scale = tid < 16 ? reduce_scale[tid] : 0.0f;
        #pragma unroll
        for (int delta = 16; delta > 0; delta >>= 1) {
          block_off = fmaxf(block_off,
              __shfl_down_sync(0xffffffff, block_off, delta));
          block_scale = fmaxf(block_scale,
              __shfl_down_sync(0xffffffff, block_scale, delta));
        }
        if (tid == 0) *converged = block_off <= tolerance * block_scale;
      }
      __syncthreads();
      if (*converged) break;
    }
  }

  if (tid < N) {
    sorted[tid] = a[tid * N + tid];
    permutation[tid] = tid;
  }
  __syncthreads();
  if (tid == 0) {
    for (int column = 1; column < N; ++column) {
      const float key = sorted[column];
      const int key_index = permutation[column];
      int position = column - 1;
      while (position >= 0 && sorted[position] > key) {
        sorted[position + 1] = sorted[position];
        permutation[position + 1] = permutation[position];
        --position;
      }
      sorted[position + 1] = key;
      permutation[position + 1] = key_index;
    }
  }
  __syncthreads();

  if (tid < N) values[(long long)matrix_id * N + tid] = sorted[tid];
  float* output = vectors + (long long)matrix_id * NN;
  for (int linear = tid; linear < NN; linear += blockDim.x) {
    const int row = linear / N;
    const int column = linear - row * N;
    output[linear] = q[row * N + permutation[column]];
  }
}
'''


def source_hash():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


@functools.cache
def kernel():
    name = "e692_n160_cyclic_jacobi"
    return sub.CUDAKernel(sub._fast_nvrtc_compile(SOURCE, name), name)


@torch.no_grad()
def jacobi(matrix, sweeps=8, tolerance=1.0e-5):
    vectors = torch.empty_like(matrix)
    values = torch.empty(matrix.shape[:-1], device=matrix.device)
    kernel().launch(
        (matrix.shape[0], 1, 1), (THREADS, 1, 1),
        (matrix, vectors, values, matrix.shape[0], sweeps, tolerance),
        shared_mem=SHARED_BYTES,
    )
    return vectors, values


def matrix_for(global_seed=None):
    declared = 1029 if global_seed is None else _combine(1029, global_seed)
    return generate_input(640, 512, 2, benchmark_input_seed(declared), "dense")


@torch.no_grad()
def capture(matrix):
    captured = []
    def wrapper(local):
        captured.append(local.clone())
        return ORIGINAL(local)
    sub._e107_eigh160 = wrapper
    try: sub.custom_kernel(matrix); torch.cuda.synchronize()
    finally: sub._e107_eigh160 = ORIGINAL
    if len(captured) != 1: raise RuntimeError(len(captured))
    return captured[0]


@contextlib.contextmanager
def variant(sweeps, tolerance):
    sub._e107_eigh160 = lambda matrix: jacobi(matrix, sweeps, tolerance)
    try: yield
    finally: sub._e107_eigh160 = ORIGINAL


@torch.no_grad()
def parent(matrix, sweeps, tolerance):
    with variant(sweeps, tolerance): return sub.custom_kernel(matrix)


def elapsed(fn):
    clear_l2_cache(); begin = torch.cuda.Event(True); end = torch.cuda.Event(True)
    begin.record(); output = fn(); end.record(); end.synchronize()
    value = float(begin.elapsed_time(end)); del output; return value


def paired(old, new, pairs):
    old(); new(); new(); old(); torch.cuda.synchronize()
    a, b, savings = [], [], []
    for index in range(pairs):
        order = (("old", old), ("new", new))
        if index & 1: order = tuple(reversed(order))
        row = {name: elapsed(fn) for name, fn in order}
        a.append(row["old"]); b.append(row["new"]); savings.append(row["old"] - row["new"])
    return {"old_ms": statistics.median(a), "new_ms": statistics.median(b),
            "saving_ms": statistics.median(savings), "wins": sum(x > 0 for x in savings),
            "pairs": pairs, "old_samples": a, "new_samples": b, "savings": savings}


@torch.no_grad()
def main():
    if source_hash() != EXPECTED_HASH: raise RuntimeError(source_hash())
    actual = matrix_for(); children = capture(actual)
    variants = ((4, 1e-4), (5, 1e-4), (6, 1e-4), (6, 1e-5),
                (7, 1e-5), (8, 1e-5))
    rows = {}
    for sweeps, tolerance in variants:
        output = jacobi(children, sweeps, tolerance)
        child_check = check_implementation(children, output)
        parent_output = parent(actual, sweeps, tolerance)
        parent_check = check_implementation(actual, parent_output)
        timing = paired(lambda: ORIGINAL(children),
                        lambda sweeps=sweeps, tolerance=tolerance:
                        jacobi(children, sweeps, tolerance), 12)
        key = str((sweeps, tolerance))
        rows[key] = {"child_check": child_check, "parent_check": parent_check,
                     "stage12": timing}
        print(key, rows[key], flush=True)
    eligible = [v for v in variants if rows[str(v)]["parent_check"][0]]
    best = max(eligible, key=lambda v: rows[str(v)]["stage12"]["saving_ms"])
    checks = []
    for seed in (17, 5907, 99173, 20260703):
        local = matrix_for(seed); output = parent(local, *best)
        checker = check_implementation(local, output)
        checks.append({"seed": seed, "checker": checker}); print("check", seed, checker, flush=True)
        if not checker[0]: break
    parent32 = None
    if len(checks) == 4 and all(r["checker"][0] for r in checks):
        parent32 = paired(lambda: sub.custom_kernel(actual),
                          lambda: parent(actual, *best), 32)
        print("parent", parent32, flush=True)
    result = {"experiment": "E692 resident n160 cyclic Jacobi", "source_hash": EXPECTED_HASH,
              "shared_bytes": SHARED_BYTES, "children_shape": list(children.shape),
              "variants": rows, "best": list(best), "checks": checks,
              "parent32": parent32,
              "decision": "GO" if parent32 and parent32["saving_ms"] >= 0.3
              and parent32["wins"] >= 24 else "NO_GO", "source_hash_after": source_hash()}
    (ROOT / "results/e692_n160_jacobi_megakernel.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__": main()
