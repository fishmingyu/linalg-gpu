"""Adapt the proven n256 TF32x3-WMMA POTRF to n96/n128/n192."""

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


@lru_cache(maxsize=None)
def tensor_potrf(n: int, warps: int):
    name = f"e292_potrf{n}_tf32x3_w{warps}"
    source = (
        sub._E084_POTRF256_SOURCE.replace(
            "constexpr int N = 256;", f"constexpr int N = {n};"
        )
        .replace("constexpr int WARPS = 16;", f"constexpr int WARPS = {warps};")
        .replace(
            "__launch_bounds__(1024, 1)",
            f"__launch_bounds__({warps * 32}, 1)",
        )
        .replace("potrf256_strided_tf32x3_w16", name)
        .replace(
            "    const float* __restrict__ diagonal_scale,\n",
            "",
        )
        .replace(
            "  if (tid == 0) *diagonal_mean = diagonal_scale[matrix_id];",
            "  if (tid == 0) {\n"
            "    float total = 0.0f;\n"
            "    #pragma unroll 1\n"
            "    for (int axis = 0; axis < N; ++axis)\n"
            "      total += source[(long long)axis * leading_dimension + axis];\n"
            "    *diagonal_mean = total * (1.0f / N);\n"
            "  }",
        )
    )
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source, name), name)


class Adapter:
    def __init__(self, n: int, warps: int):
        self.n = n
        self.warps = warps

    def launch(self, grid, block, args, shared_mem=0):
        gram, lower, batch, ridge = args
        n = self.n
        tri = n * (n + 1) // 2
        tensor_potrf(n, self.warps).launch(
            grid,
            (self.warps * 32, 1, 1),
            (gram, lower, batch, n, 0, 0, ridge),
            shared_mem=(tri + 8 + self.warps * 5 * 256) * 4,
        )


@contextmanager
def patched(n: int, warps: int):
    names = {
        96: "_rankdef_potrf96_kernel",
        128: "_e095_potrf128_kernel",
        192: "_rankdef_potrf192_kernel",
    }
    name = names[n]
    original = getattr(sub, name)
    adapter = Adapter(n, warps)
    setattr(sub, name, lambda: adapter)
    try:
        yield
    finally:
        setattr(sub, name, original)


def matrix_for(route: str):
    if route == "rankdef":
        return generate_input(
            640, 512, 0, benchmark_input_seed(770003), "rankdef"
        )
    return generate_input(
        640,
        512,
        0,
        benchmark_input_seed(780001),
        "lapack_dense_even_spectrum",
    )


def timed(function, repeats=7, warmup=3):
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
    parser.add_argument("--n", type=int, choices=(96, 128, 192), required=True)
    parser.add_argument("--warps", type=int, choices=(4, 8, 16), required=True)
    args = parser.parse_args()
    matrix = matrix_for(args.route)
    sub.custom_kernel(matrix)
    with patched(args.n, args.warps):
        median, samples, output = timed(lambda: sub.custom_kernel(matrix))
    print(
        f"route={args.route} n={args.n} warps={args.warps} "
        f"median_ms={median:.6f} samples={samples} "
        f"correct={check_implementation(matrix, output)}",
        flush=True,
    )


if __name__ == "__main__":
    main()
