"""Use the direct n256 Householder megakernel in mixed PSD/rowscale leaves."""

from __future__ import annotations

from contextlib import contextmanager
import statistics

import torch

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


BASE_PSD = sub.mixed_psd_rowscale_fused


@torch.no_grad()
def direct256(matrix: torch.Tensor, **_):
    values, vectors = sub._e208_dense1024_leaf_eigh(matrix)
    return vectors, values


@torch.no_grad()
def psd_candidate(psd, rowscale, **kwargs):
    original = sub.owned_eigh_n256
    sub.owned_eigh_n256 = direct256
    try:
        return BASE_PSD(psd, rowscale, **kwargs)
    finally:
        sub.owned_eigh_n256 = original


@contextmanager
def policy(candidate: bool):
    original = sub.mixed_psd_rowscale_fused
    if candidate:
        sub.mixed_psd_rowscale_fused = psd_candidate
    try:
        yield
    finally:
        sub.mixed_psd_rowscale_fused = original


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
    data = generate_input(
        640, 512, 2, benchmark_input_seed(770001), "mixed"
    )
    for name, candidate in (("baseline", False), ("direct256", True)):
        with policy(candidate):
            median, samples, output = timed(lambda: sub.custom_kernel(data))
        good, message = check_implementation(data, output)
        print(
            f"policy={name:9s} median_ms={median:.6f} samples={samples} "
            f"correct={good} {message}",
            flush=True,
        )


if __name__ == "__main__":
    main()
