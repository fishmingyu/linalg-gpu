"""Tune repeated-spectrum Krylov oversampling width in mixed512."""

from __future__ import annotations

from contextlib import contextmanager
import statistics

import torch

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


@contextmanager
def policy(width):
    original = sub.mixed_repeated_krylov_eigh
    if width is not None:
        sub.mixed_repeated_krylov_eigh = (
            lambda data, **_: original(data, seed_width=width)
        )
    try:
        yield
    finally:
        sub.mixed_repeated_krylov_eigh = original


def timed(function, repeats=9, warmup=2):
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
def main() -> None:
    data = generate_input(640, 512, 2, benchmark_input_seed(770001), "mixed")
    repeated = data[sub.mixed_profile_masks(data)["repeated"]].contiguous()
    passing = []
    for width in (56, 64, 68, 72, 76):
        ms, samples, output = timed(
            lambda width=width: sub.mixed_repeated_krylov_eigh(
                repeated, seed_width=width
            )
        )
        good, message = check_implementation(repeated, output)
        print(
            f"subgroup width={width} median_ms={ms:.6f} samples={samples} "
            f"correct={good} {message}",
            flush=True,
        )
        if good:
            passing.append((ms, width))

    if passing:
        _, best = min(passing)
        for name, width in (("baseline", None), ("candidate", best)):
            with policy(width):
                ms, samples, output = timed(lambda: sub.custom_kernel(data), repeats=7)
            good, message = check_implementation(data, output)
            print(
                f"parent={name:9s} width={width} median_ms={ms:.6f} "
                f"samples={samples} correct={good} {message}",
                flush=True,
            )


if __name__ == "__main__":
    main()
