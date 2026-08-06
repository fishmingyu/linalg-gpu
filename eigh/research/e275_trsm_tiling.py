"""Research sweep for the shared rankdef/LAPACK right-TRSM tiling.

The production kernel uses 32 RHS rows and a 16-column dependency panel.
This prototype varies both without changing the FP32 solve algebra, then
measures complete parents so cache/occupancy effects are represented.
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
constexpr int N = @N@;
constexpr int NN = N * N;
constexpr int ROWS = @ROWS@;
constexpr int PITCH = ROWS + 1;
constexpr int PANEL = @PANEL@;

extern "C" __global__
void @NAME@(
    const float* __restrict__ matrix,
    const float* __restrict__ lower,
    float* __restrict__ output,
    int batch,
    int rows)
{
    const int matrix_id = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    const int row_base = (int)blockIdx.y * ROWS;
    if (matrix_id >= batch) return;
    extern __shared__ float rhs[];
    const float* source = matrix + (long long)matrix_id * rows * N;
    const float* factor = lower + (long long)matrix_id * NN;
    float* destination = output + (long long)matrix_id * rows * N;

    for (int index = tid; index < N * ROWS; index += blockDim.x) {
        const int local_row = index / N;
        const int column = index - local_row * N;
        const int row = row_base + local_row;
        rhs[column * PITCH + local_row] = row < rows
            ? source[(long long)row * N + column] : 0.0f;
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
                float value = rhs[column * PITCH + local_row];
                #pragma unroll
                for (int k_offset = 0; k_offset < PANEL; ++k_offset) {
                    const int k = panel + k_offset;
                    if (k >= column) break;
                    value = fmaf(-factor[column * N + k],
                                 rhs[k * PITCH + local_row], value);
                }
                rhs[column * PITCH + local_row] =
                    value / factor[column * N + column];
            }
        }
        __syncthreads();
        const int remaining = (N - end) * ROWS;
        for (int index = tid; index < remaining; index += blockDim.x) {
            const int column = end + index / ROWS;
            const int local_row = index - (column - end) * ROWS;
            float value = rhs[column * PITCH + local_row];
            #pragma unroll
            for (int k_offset = 0; k_offset < PANEL; ++k_offset) {
                const int k = panel + k_offset;
                if (k >= N) break;
                value = fmaf(-factor[column * N + k],
                             rhs[k * PITCH + local_row], value);
            }
            rhs[column * PITCH + local_row] = value;
        }
        __syncthreads();
    }

    for (int index = tid; index < N * ROWS; index += blockDim.x) {
        const int local_row = index / N;
        const int column = index - local_row * N;
        const int row = row_base + local_row;
        if (row < rows)
            destination[(long long)row * N + column] =
                rhs[column * PITCH + local_row];
    }
}
'''


@lru_cache(maxsize=None)
def kernel_for(n: int, rhs_rows: int, panel: int, threads: int):
    shared = n * (rhs_rows + 1) * 4
    name = f"e275_trsm_n{n}_r{rhs_rows}_p{panel}_t{threads}"
    source = (
        SOURCE.replace("@N@", str(n))
        .replace("@ROWS@", str(rhs_rows))
        .replace("@PANEL@", str(panel))
        .replace("@NAME@", name)
    )
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source, name), name)


def solve(matrix: torch.Tensor, lower: torch.Tensor, rhs_rows: int, panel: int,
          threads: int):
    batch, rows, n = matrix.shape
    output = torch.empty_like(matrix)
    kernel_for(n, rhs_rows, panel, threads).launch(
        (batch, (rows + rhs_rows - 1) // rhs_rows, 1),
        (threads, 1, 1),
        (matrix, lower, output, batch, rows),
        shared_mem=n * (rhs_rows + 1) * 4,
    )
    return output


@contextmanager
def patched(n: int, rhs_rows: int, panel: int, threads: int):
    names = {
        96: "_rankdef_right_solve96",
        128: "_rankdef_right_solve128",
        192: "_rankdef_right_solve192",
    }
    name = names[n]
    original = getattr(sub, name)
    setattr(
        sub,
        name,
        lambda matrix, lower: solve(
            matrix, lower, rhs_rows, panel, threads
        ),
    )
    try:
        yield
    finally:
        setattr(sub, name, original)


def timed(function, repeats: int = 5, warmup: int = 2):
    for _ in range(warmup):
        function()
    torch.cuda.synchronize()
    samples = []
    output = None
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


def target(route: str):
    if route == "rankdef":
        matrix = generate_input(
            640, 512, 0, benchmark_input_seed(770003), "rankdef"
        )
    else:
        matrix = generate_input(
            640,
            512,
            0,
            benchmark_input_seed(780001),
            "lapack_dense_even_spectrum",
        )
    return matrix, lambda: sub.custom_kernel(matrix)


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("route", choices=("rankdef", "lapack"))
    parser.add_argument("--n", type=int, choices=(96, 128, 192), required=True)
    parser.add_argument("--rows", type=int, required=True)
    parser.add_argument("--panel", type=int, required=True)
    parser.add_argument("--threads", type=int, default=256)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    matrix, function = target(args.route)
    sub.custom_kernel(matrix)
    with patched(args.n, args.rows, args.panel, args.threads):
        median, samples, output = timed(function, repeats=args.repeats)
    good, message = check_implementation(matrix, output)
    print(
        f"route={args.route} n={args.n} rows={args.rows} "
        f"panel={args.panel} threads={args.threads} "
        f"median_ms={median:.6f} samples={samples} "
        f"correct={good} {message}",
        flush=True,
    )


if __name__ == "__main__":
    main()
