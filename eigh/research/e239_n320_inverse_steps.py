"""Repair rare zero-vector collapse in the mixed dense n320 leaf solver."""

from __future__ import annotations

from contextlib import contextmanager
from functools import lru_cache
import statistics

import torch

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


@lru_cache(maxsize=None)
def solve_kernel(steps: int):
    name = f"research_n320_solve_steps{steps}"
    source = (
        sub._e147_solve320_source()
        .replace("step < 22", f"step < {steps}")
        .replace(sub._E147_SOLVE320_NAME, name)
    )
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source, name), name)


@contextmanager
def use_steps(steps: int):
    original = sub._e147_solve320_kernel
    try:
        kernel = solve_kernel(steps)
        sub._e147_solve320_kernel = lambda: kernel
        yield
    finally:
        sub._e147_solve320_kernel = original


def timed(function, repeats=7, warmup=2):
    for _ in range(warmup):
        output = function()
        del output
    torch.cuda.synchronize()
    samples = []
    last = None
    for _ in range(repeats):
        clear_l2_cache()
        begin = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        begin.record()
        last = function()
        end.record()
        end.synchronize()
        samples.append(begin.elapsed_time(end))
    return statistics.median(samples), samples, last


@torch.no_grad()
def main():
    failure = generate_input(
        640, 512, 2, benchmark_input_seed(20260703), "mixed"
    )
    actual = generate_input(
        640, 512, 2, benchmark_input_seed(770001), "mixed"
    )
    for steps in (22, 23, 24, 26):
        with use_steps(steps):
            output = sub.custom_kernel(failure)
        good, message = check_implementation(failure, output)
        norms = output[0].square().sum(dim=1)
        minimum = float(norms.amin())
        print(
            f"failure_seed steps={steps} correct={good} "
            f"min_column_norm2={minimum:.6g} {message}",
            flush=True,
        )

    for steps in (22, 23, 24):
        with use_steps(steps):
            median, samples, output = timed(lambda: sub.custom_kernel(actual))
        good, message = check_implementation(actual, output)
        print(
            f"actual_seed steps={steps} median_ms={median:.6f} "
            f"samples={samples} correct={good} {message}",
            flush=True,
        )

    for declared_seed in (17, 5907, 99173, 20260703, 314159, 675891):
        matrix = generate_input(
            640, 512, 2, benchmark_input_seed(declared_seed), "mixed"
        )
        with use_steps(24):
            output = sub.custom_kernel(matrix)
        good, message = check_implementation(matrix, output)
        print(
            f"rotation seed={declared_seed} steps=24 correct={good} "
            f"{message}",
            flush=True,
        )


if __name__ == "__main__":
    main()
