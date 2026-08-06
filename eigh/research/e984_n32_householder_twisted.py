"""E984: fused n32 Householder + parallel Sturm/twisted eigensolver.

This replaces the serial implicit-QL tail of the earlier tridiagonal prototype
with one independent bisection/twisted recurrence per eigenpair.  The complete
fast path remains one CTA and performs the Householder backtransform in shared
memory.  The first screen targets ordinary dense inputs; clustered fallback is
added only if the fast path clears the timing gate.
"""

from __future__ import annotations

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


EXPECTED_HASH = "bad6f6e3da4ff4d71bbcea4aaf3063f695f78b45429f917bfb1194ecec34e1d4"
OUTPUT = ROOT / "results/e984_n32_householder_twisted_bad6f6e3.json"


SOURCE = r'''
#include <cuda_runtime.h>

extern "C" __global__ __launch_bounds__(512, 1)
void KERNEL_NAME(
    const float* __restrict__ input,
    float* __restrict__ vectors,
    float* __restrict__ values,
    int batch) {
  constexpr int N = 32;
  constexpr int P = 33;
  constexpr int NN = N * N;
  constexpr int STURM_STEPS = NSTEPS;
  const int matrix = blockIdx.x;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  if (matrix >= batch) return;

  __shared__ float a[N * P];
  __shared__ float reflectors[N * N];
  __shared__ float tau[N];
  __shared__ float diagonal[N];
  __shared__ float off[N];
  __shared__ float q[N * P];
  __shared__ float bounds[2];
  const float* source = input + (long long)matrix * NN;

  for (int index = tid; index < NN; index += 512) {
    const int row = index >> 5;
    const int column = index & 31;
    a[row * P + column] = source[index];
    reflectors[index] = 0.0f;
  }
  if (tid < N) tau[tid] = 0.0f;
  __syncthreads();

  // Unblocked symmetric Householder reduction.  One warp builds each
  // reflector, sixteen warps form A*v, and the CTA updates the trailing tile.
  #pragma unroll
  for (int k = 0; k < N - 1; ++k) {
    const int m = N - k - 1;
    if (warp == 0) {
      const float element = lane < m ? a[(k + 1 + lane) * P + k] : 0.0f;
      float scale = fabsf(element);
      #pragma unroll
      for (int shift = 16; shift > 0; shift >>= 1)
        scale = fmaxf(scale, __shfl_down_sync(0xffffffff, scale, shift));
      scale = __shfl_sync(0xffffffff, scale, 0);
      const float normalized = scale > 0.0f ? element / scale : 0.0f;
      float norm2 = normalized * normalized;
      #pragma unroll
      for (int shift = 16; shift > 0; shift >>= 1)
        norm2 += __shfl_down_sync(0xffffffff, norm2, shift);
      norm2 = __shfl_sync(0xffffffff, norm2, 0);
      const float norm = scale * sqrtf(norm2);
      const float first = __shfl_sync(0xffffffff, element, 0);
      const float beta = -copysignf(norm, first);
      const float denominator = first - beta;
      if (lane == 0) {
        diagonal[k] = a[k * P + k];
        off[k] = beta;
        tau[k] = norm > 0.0f ? (beta - first) / beta : 0.0f;
      }
      if (lane < m) {
        reflectors[(k + 1 + lane) * N + k] = lane == 0
            ? 1.0f
            : (norm > 0.0f ? element / denominator : 0.0f);
      }
    }
    __syncthreads();

    // q[0:m] is temporary w = tau*A*v.
    #pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
      const int local_row = warp + 16 * pass;
      if (local_row < m) {
        float dot = 0.0f;
        if (lane < m) {
          dot = a[(k + 1 + local_row) * P + (k + 1 + lane)]
              * reflectors[(k + 1 + lane) * N + k];
        }
        #pragma unroll
        for (int shift = 16; shift > 0; shift >>= 1)
          dot += __shfl_down_sync(0xffffffff, dot, shift);
        if (lane == 0) q[local_row] = tau[k] * dot;
      }
    }
    __syncthreads();
    if (warp == 0) {
      float dot = lane < m
          ? reflectors[(k + 1 + lane) * N + k] * q[lane] : 0.0f;
      #pragma unroll
      for (int shift = 16; shift > 0; shift >>= 1)
        dot += __shfl_down_sync(0xffffffff, dot, shift);
      const float correction = -0.5f * tau[k]
          * __shfl_sync(0xffffffff, dot, 0);
      if (lane < m)
        q[lane] = fmaf(
            correction, reflectors[(k + 1 + lane) * N + k], q[lane]);
    }
    __syncthreads();
    for (int index = tid; index < m * m; index += 512) {
      const int row = index / m;
      const int column = index - row * m;
      const float vr = reflectors[(k + 1 + row) * N + k];
      const float vc = reflectors[(k + 1 + column) * N + k];
      a[(k + 1 + row) * P + (k + 1 + column)] -=
          vr * q[column] + q[row] * vc;
    }
    __syncthreads();
  }
  if (tid == 0) {
    diagonal[N - 1] = a[(N - 1) * P + N - 1];
    off[N - 1] = 0.0f;
    float lower = diagonal[0] - fabsf(off[0]);
    float upper = diagonal[0] + fabsf(off[0]);
    for (int row = 1; row < N; ++row) {
      const float radius = fabsf(off[row - 1])
          + (row + 1 < N ? fabsf(off[row]) : 0.0f);
      lower = fminf(lower, diagonal[row] - radius);
      upper = fmaxf(upper, diagonal[row] + radius);
    }
    bounds[0] = lower;
    bounds[1] = upper;
  }
  __syncthreads();

  // One lane owns one eigenpair.  N=32 keeps all recurrence state in
  // registers and removes the global N^2 workspace used by large solvers.
  if (tid < N) {
    const int eigen = tid;
    float lower = bounds[0];
    float upper = bounds[1];
    #pragma unroll
    for (int step = 0; step < STURM_STEPS; ++step) {
      const float shift = 0.5f * (lower + upper);
      float pivot = diagonal[0] - shift;
      int count = pivot < 0.0f;
      #pragma unroll
      for (int row = 1; row < N; ++row) {
        if (fabsf(pivot) < 1.0e-12f)
          pivot = copysignf(1.0e-12f, pivot == 0.0f ? -1.0f : pivot);
        pivot = diagonal[row] - shift
            - off[row - 1] * off[row - 1] / pivot;
        count += pivot < 0.0f;
      }
      if (count <= eigen) lower = shift;
      else upper = shift;
    }
    const float eigenvalue = 0.5f * (lower + upper);
    float left[N];
    float right[N];
    float x[N];
    float pivot = diagonal[0] - eigenvalue;
    if (fabsf(pivot) < 1.0e-10f)
      pivot = copysignf(1.0e-10f, pivot == 0.0f ? 1.0f : pivot);
    left[0] = pivot;
    #pragma unroll
    for (int row = 1; row < N; ++row) {
      pivot = diagonal[row] - eigenvalue
          - off[row - 1] * off[row - 1] / left[row - 1];
      if (fabsf(pivot) < 1.0e-10f)
        pivot = copysignf(1.0e-10f, pivot == 0.0f ? 1.0f : pivot);
      left[row] = pivot;
    }
    pivot = diagonal[N - 1] - eigenvalue;
    if (fabsf(pivot) < 1.0e-10f)
      pivot = copysignf(1.0e-10f, pivot == 0.0f ? 1.0f : pivot);
    right[N - 1] = pivot;
    #pragma unroll
    for (int row = N - 2; row >= 0; --row) {
      pivot = diagonal[row] - eigenvalue
          - off[row] * off[row] / right[row + 1];
      if (fabsf(pivot) < 1.0e-10f)
        pivot = copysignf(1.0e-10f, pivot == 0.0f ? 1.0f : pivot);
      right[row] = pivot;
    }
    int twist = 0;
    float gamma = diagonal[0] - eigenvalue
        - off[0] * off[0] / right[1];
    float minimum = fabsf(gamma);
    #pragma unroll
    for (int row = 1; row < N; ++row) {
      gamma = diagonal[row] - eigenvalue
          - off[row - 1] * off[row - 1] / left[row - 1];
      if (row + 1 < N)
        gamma -= off[row] * off[row] / right[row + 1];
      if (fabsf(gamma) < minimum) {
        minimum = fabsf(gamma);
        twist = row;
      }
    }
    #pragma unroll
    for (int row = 0; row < N; ++row) x[row] = 0.0f;
    x[twist] = 1.0f;
    #pragma unroll
    for (int row = twist - 1; row >= 0; --row)
      x[row] = -off[row] / left[row] * x[row + 1];
    #pragma unroll
    for (int row = twist + 1; row < N; ++row)
      x[row] = -off[row - 1] / right[row] * x[row - 1];
    float norm2 = 0.0f;
    #pragma unroll
    for (int row = 0; row < N; ++row) norm2 = fmaf(x[row], x[row], norm2);
    const float inverse = rsqrtf(fmaxf(norm2, 1.0e-30f));
    #pragma unroll
    for (int row = 0; row < N; ++row)
      q[row * P + eigen] = x[row] * inverse;
    values[(long long)matrix * N + eigen] = eigenvalue;
  }
  __syncthreads();

  // Ordered adjacent MGS is inactive on the normal dense path and repairs
  // modest tridiagonal clusters without perturbing separated eigenvectors.
  if (warp == 0) {
    #pragma unroll
    for (int column = 1; column < N; ++column) {
      const float gap = values[(long long)matrix * N + column]
          - values[(long long)matrix * N + column - 1];
      if (gap < 5.0e-3f) {
        float dot = q[lane * P + column - 1] * q[lane * P + column];
        #pragma unroll
        for (int shift = 16; shift > 0; shift >>= 1)
          dot += __shfl_down_sync(0xffffffff, dot, shift);
        dot = __shfl_sync(0xffffffff, dot, 0);
        const float inverse = rsqrtf(fmaxf(1.0f - dot * dot, 1.0e-12f));
        q[lane * P + column] =
            (q[lane * P + column] - dot * q[lane * P + column - 1])
            * inverse;
      }
    }
  }
  __syncthreads();

  // Apply H0 H1 ... H30 to every tridiagonal eigenvector.  Each lane owns a
  // complete column, so no synchronization is needed inside this loop.
  if (tid < N) {
    const int eigen = tid;
    float x[N];
    #pragma unroll
    for (int row = 0; row < N; ++row) x[row] = q[row * P + eigen];
    #pragma unroll
    for (int k = N - 2; k >= 0; --k) {
      float dot = 0.0f;
      #pragma unroll
      for (int row = k + 1; row < N; ++row)
        dot = fmaf(reflectors[row * N + k], x[row], dot);
      const float scale = tau[k] * dot;
      #pragma unroll
      for (int row = k + 1; row < N; ++row)
        x[row] = fmaf(-scale, reflectors[row * N + k], x[row]);
    }
    float* output = vectors + (long long)matrix * NN;
    #pragma unroll
    for (int row = 0; row < N; ++row)
      output[row * N + eigen] = x[row];
  }
}
'''


def make_kernel(steps: int):
    name = f"e984_n32_householder_twisted_s{steps}"
    source = SOURCE.replace("KERNEL_NAME", name).replace("NSTEPS", str(steps))
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source, name), name)


@torch.no_grad()
def solve(kernel, matrix: torch.Tensor):
    vectors = torch.empty_like(matrix)
    values = torch.empty(matrix.shape[:-1], device=matrix.device)
    kernel.launch(
        (matrix.shape[0], 1, 1),
        (512, 1, 1),
        (matrix, vectors, values, matrix.shape[0]),
    )
    return vectors, values


def repeated_timing(function, repetitions: int = 1000):
    for _ in range(10):
        function()
    torch.cuda.synchronize()
    samples = []
    for _ in range(9):
        begin = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        begin.record()
        for _ in range(repetitions):
            function()
        end.record()
        end.synchronize()
        samples.append(float(begin.elapsed_time(end)) / repetitions)
    return {
        "median_ms": statistics.median(samples),
        "best_ms": min(samples),
        "samples_ms": samples,
    }


@torch.no_grad()
def main():
    digest = hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()
    if digest != EXPECTED_HASH:
        raise RuntimeError(f"source drift: {digest}")
    kernels = {steps: make_kernel(steps) for steps in (22, 24, 26)}
    dense = generate_input(20, 32, 1, 42, "dense")
    rows = {}
    for steps, kernel in kernels.items():
        output = solve(kernel, dense)
        rows[str(steps)] = {
            "dense_checker": list(check_implementation(dense, output)),
            "timing": repeated_timing(lambda k=kernel: solve(k, dense)),
        }
        print(steps, rows[str(steps)], flush=True)
    baseline = repeated_timing(lambda: sub._small_jacobi_eigh(dense))

    best_steps = min(
        (
            steps
            for steps in kernels
            if rows[str(steps)]["dense_checker"][0]
        ),
        key=lambda steps: rows[str(steps)]["timing"]["median_ms"],
    )
    structures = []
    cases = (
        ("dense", 1),
        ("spectrum", 4),
        ("psd", 2),
        ("rankdef", 0),
        ("nearrank", 0),
        ("repeated", 0),
        ("clustered", 0),
        ("diagonal", 1),
        ("band", 0),
        ("rowscale", 0),
        ("mixed", 2),
        ("lapack_dense_geometric_spectrum", 0),
        ("lapack_random_symmetric_high_magnitude", 0),
        ("lapack_random_symmetric_low_magnitude", 0),
    )
    for case, cond in cases:
        for seed in (1, 17, 1234):
            value = generate_input(20, 32, cond, seed, case)
            checker = check_implementation(
                value, solve(kernels[best_steps], value)
            )
            structures.append(
                {
                    "case": case,
                    "cond": cond,
                    "seed": seed,
                    "checker": list(checker),
                }
            )
            if not checker[0]:
                print("FAIL", structures[-1], flush=True)
                break
        else:
            print("PASS", case, flush=True)
    result = {
        "experiment": "E984 fused n32 Householder twisted",
        "submission_sha256": digest,
        "baseline": baseline,
        "variants": rows,
        "best_steps": best_steps,
        "structures": structures,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
