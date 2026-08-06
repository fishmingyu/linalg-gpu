"""Shrink the LAPACK-even fixed-window certificate without losing repairs."""

from __future__ import annotations

from contextlib import contextmanager
import statistics

import torch

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


@contextmanager
def certificate_width(second_left: int):
    original = sub._certify_eigh_output

    @torch.no_grad()
    def wrapped(data, vectors, values, windows=(), **kwargs):
        return original(
            data,
            vectors,
            values,
            ((1, 4, -8, 9), (3, 4, second_left, 9)),
            **kwargs,
        )

    try:
        sub._certify_eigh_output = wrapped
        yield
    finally:
        sub._certify_eigh_output = original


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


def lapack_input(declared_seed: int):
    return generate_input(
        640,
        512,
        0,
        benchmark_input_seed(declared_seed),
        "lapack_dense_even_spectrum",
    )


@torch.no_grad()
def main():
    actual = lapack_input(780001)
    for second_left in (-32, -24, -16, -8):
        with certificate_width(second_left):
            median, samples, output = timed(lambda: sub.custom_kernel(actual))
        good, message = check_implementation(actual, output)
        print(
            f"left={second_left} median_ms={median:.6f} samples={samples} "
            f"correct={good} {message}",
            flush=True,
        )

    hard_seeds = (99173, 20260703, 314159, 8675309)
    for declared_seed in hard_seeds:
        matrix = lapack_input(declared_seed)
        for second_left in (-24, -16, -8):
            with certificate_width(second_left):
                output = sub.custom_kernel(matrix)
            good, message = check_implementation(matrix, output)
            print(
                f"seed={declared_seed} left={second_left} correct={good} "
                f"{message}",
                flush=True,
            )


if __name__ == "__main__":
    main()
