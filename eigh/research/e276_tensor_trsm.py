"""Adapt the owned n256 TF32-WMMA TRSM update to n96/n128/n192.

The diagonal panel solve remains FP32 and dependency ordered.  Only the
rank-16 trailing updates use TF32 tensor cores, matching the proven n256
asset.  Complete-parent checks decide whether accumulated CQR error is safe.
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


@lru_cache(maxsize=None)
def kernel_for(n: int):
    name = f"e276_right_trsm{n}_wmma_tf32x1_w4"
    source = (
        sub._E084_TENSOR_TRSM256_SOURCE.replace(
            "constexpr int N = 256;", f"constexpr int N = {n};"
        )
        .replace(
            "right_trsm256_wmma_tf32x1_w4",
            name,
        )
    )
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source, name), name)


def solve(matrix: torch.Tensor, lower: torch.Tensor) -> torch.Tensor:
    batch, rows, n = matrix.shape
    output = torch.empty_like(matrix)
    kernel_for(n).launch(
        (batch, (rows + 31) // 32, 1),
        (128, 1, 1),
        (
            matrix,
            lower,
            output,
            batch,
            rows,
            n,
            0,
            0,
            rows,
            n,
            0,
        ),
        shared_mem=(n * 32 + 4 * 3 * 256) * 4,
    )
    return output


@contextmanager
def patched(ns: tuple[int, ...]):
    names = {
        96: "_rankdef_right_solve96",
        128: "_rankdef_right_solve128",
        192: "_rankdef_right_solve192",
    }
    originals = {}
    try:
        for n in ns:
            name = names[n]
            originals[name] = getattr(sub, name)
            setattr(sub, name, solve)
        yield
    finally:
        for name, original in originals.items():
            setattr(sub, name, original)


def target(route: str):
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
    parser.add_argument("--repeats", type=int, default=7)
    args = parser.parse_args()
    matrix = target(args.route)
    sub.custom_kernel(matrix)
    with patched(tuple(args.n)):
        median, samples, output = timed(
            lambda: sub.custom_kernel(matrix), repeats=args.repeats
        )
    good, message = check_implementation(matrix, output)
    print(
        f"route={args.route} n={args.n} median_ms={median:.6f} "
        f"samples={samples} correct={good} {message}",
        flush=True,
    )


if __name__ == "__main__":
    main()
