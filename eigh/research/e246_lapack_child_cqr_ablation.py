"""Ablate one of three LAPACK-even child CQR128 checkpoints."""

from __future__ import annotations

from contextlib import contextmanager
import statistics

import torch

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


@contextmanager
def skip_child_checkpoint(skip_index: int | None):
    original = sub._lapack_child_cqr128
    state = {"index": 0}

    @torch.no_grad()
    def wrapped(matrix: torch.Tensor):
        index = state["index"] % 3
        state["index"] += 1
        if index == skip_index:
            return sub.normalize_columns_(matrix)
        return original(matrix)

    try:
        sub._lapack_child_cqr128 = wrapped
        yield
    finally:
        sub._lapack_child_cqr128 = original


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
    data = lapack_input(780001)
    passing = []
    for skip in (None, 0, 1):
        with skip_child_checkpoint(skip):
            median, samples, output = timed(lambda: sub.custom_kernel(data))
        good, message = check_implementation(data, output)
        print(
            f"skip={skip} median_ms={median:.6f} samples={samples} "
            f"correct={good} {message}",
            flush=True,
        )
        if good and skip is not None:
            passing.append((median, skip))
    if not passing:
        return
    _, selected = min(passing)
    for declared_seed in (17, 5907, 99173, 20260703, 314159, 675891):
        matrix = lapack_input(declared_seed)
        with skip_child_checkpoint(selected):
            output = sub.custom_kernel(matrix)
        good, message = check_implementation(matrix, output)
        print(
            f"seed={declared_seed} skip={selected} correct={good} {message}",
            flush=True,
        )


if __name__ == "__main__":
    main()
