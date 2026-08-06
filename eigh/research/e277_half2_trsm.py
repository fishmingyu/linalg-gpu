"""Half2-vectorized trailing updates for the small owned right-TRSM.

Panel solves are still evaluated in FP32.  Solved RHS values are quantized to
FP16 in shared memory so each trailing-update thread advances two independent
RHS rows with one half2 FMA.  The parent residual/certificate is authoritative.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from functools import lru_cache
import statistics

import torch

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


SOURCE = r'''
#include <cuda_runtime.h>
#include <cuda_fp16.h>
constexpr int N = @N@;
constexpr int NN = N * N;
constexpr int ROWS = 32;
constexpr int PAIRS = 16;
constexpr int PANEL = 16;

extern "C" __global__
void @NAME@(
    const float* __restrict__ matrix,
    const float* __restrict__ lower,
    float* __restrict__ output,
    int batch,
    int rows) {
  const int matrix_id = blockIdx.x;
  const int tid = threadIdx.x;
  const int row_base = blockIdx.y * ROWS;
  if (matrix_id >= batch) return;
  extern __shared__ __half rhs[];
  const float* source = matrix + (long long)matrix_id * rows * N;
  const float* factor = lower + (long long)matrix_id * NN;
  float* destination = output + (long long)matrix_id * rows * N;

  for (int index = tid; index < N * ROWS; index += blockDim.x) {
    const int column = index / ROWS;
    const int local_row = index - column * ROWS;
    const int row = row_base + local_row;
    const float value = row < rows
        ? source[(long long)row * N + column] : 0.0f;
    rhs[column * ROWS + local_row] = __float2half_rn(value);
  }
  __syncthreads();

  #pragma unroll 1
  for (int panel = 0; panel < N; panel += PANEL) {
    const int end = min(panel + PANEL, N);
    if (tid < ROWS) {
      const int local_row = tid;
      #pragma unroll
      for (int offset = 0; offset < PANEL; ++offset) {
        const int column = panel + offset;
        if (column >= N) break;
        float value = __half2float(rhs[column * ROWS + local_row]);
        #pragma unroll
        for (int k_offset = 0; k_offset < PANEL; ++k_offset) {
          const int k = panel + k_offset;
          if (k >= column) break;
          value = fmaf(-factor[column * N + k],
                       __half2float(rhs[k * ROWS + local_row]), value);
        }
        rhs[column * ROWS + local_row] = __float2half_rn(
            value / factor[column * N + column]);
      }
    }
    __syncthreads();

    const int remaining = (N - end) * PAIRS;
    for (int index = tid; index < remaining; index += blockDim.x) {
      const int column = end + index / PAIRS;
      const int pair = index - (column - end) * PAIRS;
      __half2 value = reinterpret_cast<__half2*>(
          rhs + column * ROWS)[pair];
      #pragma unroll
      for (int k_offset = 0; k_offset < PANEL; ++k_offset) {
        const int k = panel + k_offset;
        if (k >= N) break;
        const __half coefficient = __float2half_rn(
            -factor[column * N + k]);
        const __half2 coefficient2 = __halves2half2(coefficient, coefficient);
        const __half2 source2 = reinterpret_cast<__half2*>(
            rhs + k * ROWS)[pair];
        value = __hfma2(coefficient2, source2, value);
      }
      reinterpret_cast<__half2*>(rhs + column * ROWS)[pair] = value;
    }
    __syncthreads();
  }

  for (int index = tid; index < N * ROWS; index += blockDim.x) {
    const int column = index / ROWS;
    const int local_row = index - column * ROWS;
    const int row = row_base + local_row;
    if (row < rows)
      destination[(long long)row * N + column] =
          __half2float(rhs[column * ROWS + local_row]);
  }
}
'''


@lru_cache(maxsize=None)
def kernel_for(n: int):
    name = f"e277_right_trsm{n}_half2"
    source = SOURCE.replace("@N@", str(n)).replace("@NAME@", name)
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source, name), name)


def solve(matrix: torch.Tensor, lower: torch.Tensor) -> torch.Tensor:
    batch, rows, n = matrix.shape
    output = torch.empty_like(matrix)
    kernel_for(n).launch(
        (batch, (rows + 31) // 32, 1),
        (256, 1, 1),
        (matrix, lower, output, batch, rows),
        shared_mem=n * 32 * 2,
    )
    return output


@contextmanager
def patched(ns: tuple[int, ...]):
    mapping = {
        96: "_rankdef_right_solve96",
        128: "_rankdef_right_solve128",
        192: "_rankdef_right_solve192",
    }
    originals = {}
    try:
        for n in ns:
            originals[n] = getattr(sub, mapping[n])
            setattr(sub, mapping[n], solve)
        yield
    finally:
        for n, original in originals.items():
            setattr(sub, mapping[n], original)


def matrix_for(route: str):
    if route == "rankdef":
        return generate_input(
            640, 512, 0, benchmark_input_seed(770003), "rankdef"
        )
    return generate_input(
        640, 512, 0, benchmark_input_seed(780001),
        "lapack_dense_even_spectrum",
    )


def timed(function, repeats=7, warmup=2):
    for _ in range(warmup):
        output = function()
    torch.cuda.synchronize()
    samples = []
    for _ in range(repeats):
        clear_l2_cache()
        begin = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        begin.record()
        output = function()
        end.record()
        end.synchronize()
        samples.append(begin.elapsed_time(end))
    return statistics.median(samples), samples, output


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("route", choices=("rankdef", "lapack"))
    parser.add_argument("--n", type=int, action="append", required=True)
    args = parser.parse_args()
    matrix = matrix_for(args.route)
    sub.custom_kernel(matrix)
    with patched(tuple(args.n)):
        median, samples, output = timed(lambda: sub.custom_kernel(matrix))
    good, message = check_implementation(matrix, output)
    print(
        f"route={args.route} n={args.n} median_ms={median:.6f} "
        f"samples={samples} correct={good} {message}",
        flush=True,
    )


if __name__ == "__main__":
    main()
