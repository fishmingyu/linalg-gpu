"""E989A: split n32 Householder reduction and parallel tridiagonal solve.

The first kernel writes reflectors/tau/tridiagonal state.  The second kernel
uses sixteen warps, two eigenpairs per warp.  It compares the ordinary serial
Sturm recurrence with a warp-prefix characteristic-polynomial count and uses
warp-parallel Householder backtransform in both variants.

This is deliberately a public-dense feasibility screen.  It never mutates the
submission and source-locks the frozen E961 candidate.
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
OUTPUT = ROOT / "results/e989a_n32_split_parallel_tri_bad6f6e3.json"
WORK_FLOATS = 32 * 32 + 3 * 32


REDUCE_SOURCE = r'''
#include <cuda_runtime.h>

extern "C" __global__ __launch_bounds__(512, 1)
void e989a_n32_reduce(
    const float* __restrict__ input,
    float* __restrict__ workspace,
    int batch) {
  constexpr int N = 32;
  constexpr int P = 33;
  constexpr int NN = N * N;
  constexpr int WORK = NN + 3 * N;
  const int matrix = blockIdx.x;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  if (matrix >= batch) return;

  __shared__ float a[N * P];
  __shared__ float reflectors[NN];
  __shared__ float tau[N];
  __shared__ float diagonal[N];
  __shared__ float off[N];
  __shared__ float w[N];
  const float* source = input + (long long)matrix * NN;
  float* target = workspace + (long long)matrix * WORK;

  for (int index = tid; index < NN; index += 512) {
    const int row = index >> 5;
    const int column = index & 31;
    a[row * P + column] = source[index];
    reflectors[index] = 0.0f;
  }
  if (tid < N) tau[tid] = 0.0f;
  __syncthreads();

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
        if (lane == 0) w[local_row] = tau[k] * dot;
      }
    }
    __syncthreads();
    if (warp == 0) {
      float dot = lane < m
          ? reflectors[(k + 1 + lane) * N + k] * w[lane] : 0.0f;
      #pragma unroll
      for (int shift = 16; shift > 0; shift >>= 1)
        dot += __shfl_down_sync(0xffffffff, dot, shift);
      const float correction = -0.5f * tau[k]
          * __shfl_sync(0xffffffff, dot, 0);
      if (lane < m)
        w[lane] = fmaf(
            correction, reflectors[(k + 1 + lane) * N + k], w[lane]);
    }
    __syncthreads();
    for (int index = tid; index < m * m; index += 512) {
      const int row = index / m;
      const int column = index - row * m;
      const float vr = reflectors[(k + 1 + row) * N + k];
      const float vc = reflectors[(k + 1 + column) * N + k];
      a[(k + 1 + row) * P + (k + 1 + column)] -=
          vr * w[column] + w[row] * vc;
    }
    __syncthreads();
  }
  if (tid == 0) {
    diagonal[N - 1] = a[(N - 1) * P + N - 1];
    off[N - 1] = 0.0f;
  }
  __syncthreads();
  for (int index = tid; index < NN; index += 512)
    target[index] = reflectors[index];
  if (tid < N) {
    target[NN + tid] = tau[tid];
    target[NN + N + tid] = diagonal[tid];
    target[NN + 2 * N + tid] = off[tid];
  }
}
'''


SOLVE_SOURCE = r'''
#include <cuda_runtime.h>

__device__ __forceinline__ int serial_sturm(
    const float* diagonal, const float* off, float shift) {
  float pivot = diagonal[0] - shift;
  int count = pivot < 0.0f;
  #pragma unroll
  for (int row = 1; row < 32; ++row) {
    if (fabsf(pivot) < 1.0e-12f)
      pivot = copysignf(1.0e-12f, pivot == 0.0f ? -1.0f : pivot);
    pivot = diagonal[row] - shift
        - off[row - 1] * off[row - 1] / pivot;
    count += pivot < 0.0f;
  }
  return count;
}

__device__ __forceinline__ int prefix_sturm(
    const float* diagonal, const float* off, float shift, int lane) {
  // Characteristic-polynomial recurrence as an inclusive prefix product:
  // [p_i,p_{i-1}]' = [[d_i-x,-e_{i-1}^2],[1,0]] [p_{i-1},p_{i-2}]'.
  // Positive normalization after each composition preserves all signs.
  float a = diagonal[lane] - shift;
  float b = lane == 0 ? 0.0f : -off[lane - 1] * off[lane - 1];
  float c = 1.0f;
  float d = 0.0f;
  float scale = fmaxf(fmaxf(fabsf(a), fabsf(b)), 1.0f);
  a /= scale;
  b /= scale;
  c /= scale;
  #pragma unroll
  for (int delta = 1; delta < 32; delta <<= 1) {
    const float pa = __shfl_up_sync(0xffffffff, a, delta);
    const float pb = __shfl_up_sync(0xffffffff, b, delta);
    const float pc = __shfl_up_sync(0xffffffff, c, delta);
    const float pd = __shfl_up_sync(0xffffffff, d, delta);
    if (lane >= delta) {
      const float na = fmaf(a, pa, b * pc);
      const float nb = fmaf(a, pb, b * pd);
      const float nc = fmaf(c, pa, d * pc);
      const float nd = fmaf(c, pb, d * pd);
      const float norm = fmaxf(
          fmaxf(fabsf(na), fabsf(nb)),
          fmaxf(fabsf(nc), fmaxf(fabsf(nd), 1.0e-30f)));
      a = na / norm;
      b = nb / norm;
      c = nc / norm;
      d = nd / norm;
    }
  }
  const int negative = signbit(a);
  const int shuffled_previous =
      __shfl_up_sync(0xffffffff, negative, 1);
  const int previous = lane == 0 ? 0 : shuffled_previous;
  const unsigned transitions = __ballot_sync(
      0xffffffff, negative != previous);
  return __popc(transitions);
}

extern "C" __global__ __launch_bounds__(512, 1)
void KERNEL_NAME(
    const float* __restrict__ workspace,
    float* __restrict__ vectors,
    float* __restrict__ values,
    int batch) {
  constexpr int N = 32;
  constexpr int P = 33;
  constexpr int NN = N * N;
  constexpr int WORK = NN + 3 * N;
  constexpr int STEPS = NSTEPS;
  const int matrix = blockIdx.x;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  if (matrix >= batch) return;

  __shared__ float reflectors[NN];
  __shared__ float tau[N];
  __shared__ float diagonal[N];
  __shared__ float off[N];
  __shared__ float z[N * P];
  __shared__ float bounds[2];
  __shared__ float eigenvalues[N];
  __shared__ float left[16 * N];
  __shared__ float right[16 * N];
  __shared__ float scratch[16 * N];
  const float* source = workspace + (long long)matrix * WORK;
  for (int index = tid; index < NN; index += 512)
    reflectors[index] = source[index];
  if (tid < N) {
    tau[tid] = source[NN + tid];
    diagonal[tid] = source[NN + N + tid];
    off[tid] = source[NN + 2 * N + tid];
  }
  __syncthreads();

  if (tid == 0) {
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

  #pragma unroll
  for (int pass = 0; pass < 2; ++pass) {
    const int eigen = warp + 16 * pass;
    float lower_bound = bounds[0];
    float upper_bound = bounds[1];
    #pragma unroll
    for (int step = 0; step < STEPS; ++step) {
      const float shift = 0.5f * (lower_bound + upper_bound);
#if PREFIX_STURM
      const int count = prefix_sturm(diagonal, off, shift, lane);
#else
      int count = 0;
      if (lane == 0) count = serial_sturm(diagonal, off, shift);
      count = __shfl_sync(0xffffffff, count, 0);
#endif
      if (count <= eigen) lower_bound = shift;
      else upper_bound = shift;
    }
    const float eigenvalue = 0.5f * (lower_bound + upper_bound);
    if (lane == 0) {
      eigenvalues[eigen] = eigenvalue;
      float pivot = diagonal[0] - eigenvalue;
      if (fabsf(pivot) < 1.0e-10f)
        pivot = copysignf(1.0e-10f, pivot == 0.0f ? 1.0f : pivot);
      left[warp * N] = pivot;
      #pragma unroll
      for (int row = 1; row < N; ++row) {
        pivot = diagonal[row] - eigenvalue
            - off[row - 1] * off[row - 1] / left[warp * N + row - 1];
        if (fabsf(pivot) < 1.0e-10f)
          pivot = copysignf(1.0e-10f, pivot == 0.0f ? 1.0f : pivot);
        left[warp * N + row] = pivot;
      }
      pivot = diagonal[N - 1] - eigenvalue;
      if (fabsf(pivot) < 1.0e-10f)
        pivot = copysignf(1.0e-10f, pivot == 0.0f ? 1.0f : pivot);
      right[warp * N + N - 1] = pivot;
      #pragma unroll
      for (int row = N - 2; row >= 0; --row) {
        pivot = diagonal[row] - eigenvalue
            - off[row] * off[row] / right[warp * N + row + 1];
        if (fabsf(pivot) < 1.0e-10f)
          pivot = copysignf(1.0e-10f, pivot == 0.0f ? 1.0f : pivot);
        right[warp * N + row] = pivot;
      }
      int twist = 0;
      float gamma = diagonal[0] - eigenvalue
          - off[0] * off[0] / right[warp * N + 1];
      float minimum = fabsf(gamma);
      #pragma unroll
      for (int row = 1; row < N; ++row) {
        gamma = diagonal[row] - eigenvalue
            - off[row - 1] * off[row - 1] / left[warp * N + row - 1];
        if (row + 1 < N)
          gamma -= off[row] * off[row] / right[warp * N + row + 1];
        if (fabsf(gamma) < minimum) {
          minimum = fabsf(gamma);
          twist = row;
        }
      }
      for (int row = 0; row < N; ++row)
        scratch[warp * N + row] = 0.0f;
      scratch[warp * N + twist] = 1.0f;
      for (int row = twist - 1; row >= 0; --row)
        scratch[warp * N + row] = -off[row] / left[warp * N + row]
            * scratch[warp * N + row + 1];
      for (int row = twist + 1; row < N; ++row)
        scratch[warp * N + row] = -off[row - 1] / right[warp * N + row]
            * scratch[warp * N + row - 1];
    }
    __syncwarp();
    float x = scratch[warp * N + lane];
    float norm2 = x * x;
    #pragma unroll
    for (int shift = 16; shift > 0; shift >>= 1)
      norm2 += __shfl_down_sync(0xffffffff, norm2, shift);
    const float inverse = rsqrtf(fmaxf(
        __shfl_sync(0xffffffff, norm2, 0), 1.0e-30f));
    z[lane * P + eigen] = x * inverse;
  }
  __syncthreads();

  if (warp == 0) {
    #pragma unroll
    for (int column = 1; column < N; ++column) {
      const float gap = eigenvalues[column] - eigenvalues[column - 1];
      if (gap < 5.0e-3f) {
        float dot = z[lane * P + column - 1] * z[lane * P + column];
        #pragma unroll
        for (int shift = 16; shift > 0; shift >>= 1)
          dot += __shfl_down_sync(0xffffffff, dot, shift);
        dot = __shfl_sync(0xffffffff, dot, 0);
        const float inverse = rsqrtf(fmaxf(1.0f - dot * dot, 1.0e-12f));
        z[lane * P + column] =
            (z[lane * P + column] - dot * z[lane * P + column - 1])
            * inverse;
      }
    }
  }
  __syncthreads();

  float* output = vectors + (long long)matrix * NN;
  #pragma unroll
  for (int pass = 0; pass < 2; ++pass) {
    const int eigen = warp + 16 * pass;
    float x = z[lane * P + eigen];
    #pragma unroll
    for (int k = N - 2; k >= 0; --k) {
      const float vk = lane > k ? reflectors[lane * N + k] : 0.0f;
      float dot = vk * x;
      #pragma unroll
      for (int shift = 16; shift > 0; shift >>= 1)
        dot += __shfl_down_sync(0xffffffff, dot, shift);
      dot = __shfl_sync(0xffffffff, dot, 0);
      if (lane > k) x = fmaf(-tau[k] * dot, vk, x);
    }
    output[lane * N + eigen] = x;
    if (lane == 0)
      values[(long long)matrix * N + eigen] = eigenvalues[eigen];
  }
}
'''


def make_reduce():
    name = "e989a_n32_reduce"
    return sub.CUDAKernel(sub._fast_nvrtc_compile(REDUCE_SOURCE, name), name)


def make_solve(steps: int, prefix: bool):
    flavor = "prefix" if prefix else "serial"
    name = f"e989a_n32_{flavor}_s{steps}"
    source = (
        SOLVE_SOURCE.replace("KERNEL_NAME", name)
        .replace("NSTEPS", str(steps))
        .replace("PREFIX_STURM", "1" if prefix else "0")
    )
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source, name), name)


@torch.no_grad()
def reduce(reduce_kernel, matrix: torch.Tensor, workspace=None):
    if workspace is None:
        workspace = torch.empty(
            (matrix.shape[0], WORK_FLOATS),
            dtype=matrix.dtype,
            device=matrix.device,
        )
    reduce_kernel.launch(
        (matrix.shape[0], 1, 1),
        (512, 1, 1),
        (matrix, workspace, matrix.shape[0]),
    )
    return workspace


@torch.no_grad()
def solve_stage(solve_kernel, workspace, vectors=None, values=None):
    batch = workspace.shape[0]
    if vectors is None:
        vectors = torch.empty((batch, 32, 32), device=workspace.device)
    if values is None:
        values = torch.empty((batch, 32), device=workspace.device)
    solve_kernel.launch(
        (batch, 1, 1),
        (512, 1, 1),
        (workspace, vectors, values, batch),
    )
    return vectors, values


@torch.no_grad()
def solve(reduce_kernel, solve_kernel, matrix: torch.Tensor):
    workspace = reduce(reduce_kernel, matrix)
    return solve_stage(solve_kernel, workspace)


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
    reduce_kernel = make_reduce()
    variants = {
        (prefix, steps): make_solve(steps, prefix)
        for prefix in (False, True)
        for steps in (18, 20, 22)
    }
    dense = generate_input(20, 32, 1, 42, "dense")
    workspace = reduce(reduce_kernel, dense)
    vectors = torch.empty_like(dense)
    values = torch.empty(dense.shape[:-1], device=dense.device)
    rows = {}
    for (prefix, steps), kernel in variants.items():
        label = f"{'prefix' if prefix else 'serial'}_s{steps}"
        output = solve_stage(kernel, workspace)
        rows[label] = {
            "dense_checker": list(check_implementation(dense, output)),
            "solve_stage": repeated_timing(
                lambda k=kernel: solve_stage(k, workspace, vectors, values)
            ),
            "end_to_end": repeated_timing(
                lambda k=kernel: solve(reduce_kernel, k, dense)
            ),
        }
        print(label, rows[label], flush=True)
    baseline = repeated_timing(lambda: sub._small_jacobi_eigh(dense))
    reduce_timing = repeated_timing(
        lambda: reduce(reduce_kernel, dense, workspace)
    )
    result = {
        "experiment": "E989A split n32 Householder + parallel triangular solve",
        "submission_sha256": digest,
        "baseline": baseline,
        "reduce_stage": reduce_timing,
        "variants": rows,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
