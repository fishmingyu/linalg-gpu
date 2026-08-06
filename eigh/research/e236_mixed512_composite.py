"""Complete-parent A/B for three independently validated mixed512 changes."""

from __future__ import annotations

from contextlib import contextmanager
import statistics

import torch

import submission as sub
from reference import check_implementation, generate_input
from research import prototype_exact1024 as proto
from research.benchmark_inputs import benchmark_input_seed
from research.e234_band512_dual_block import dual_block_reduce
from research.e235_spectrum512_sign import spectrum_eigh
from utils import clear_l2_cache


@torch.no_grad()
def sparse_wy(vectors: torch.Tensor, reflectors: torch.Tensor, **_):
    return proto.band32_backtransform_precomputed_wy_n512(
        vectors,
        reflectors,
        precision_pattern=(True, True, True),
    )


@torch.no_grad()
def spectrum19(matrix: torch.Tensor):
    return spectrum_eigh(matrix, sign_steps=19, radius_factor=1.2)


@contextmanager
def variant(*, dual: bool, wy: bool, sign19: bool):
    old_reduce = sub._e214_band32_to_tridiagonal_n512
    old_back = sub._e095_band32_backtransform
    old_spectrum = sub._e211_mixed_spectrum512
    try:
        if dual:
            sub._e214_band32_to_tridiagonal_n512 = dual_block_reduce
        if wy:
            sub._e095_band32_backtransform = sparse_wy
        if sign19:
            sub._e211_mixed_spectrum512 = spectrum19
        yield
    finally:
        sub._e214_band32_to_tridiagonal_n512 = old_reduce
        sub._e095_band32_backtransform = old_back
        sub._e211_mixed_spectrum512 = old_spectrum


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
    data = generate_input(
        640, 512, 2, benchmark_input_seed(770001), "mixed"
    )
    configs = (
        ("baseline", False, False, False),
        ("sign19", False, False, True),
        ("dual", True, False, False),
        ("wy", False, True, False),
        ("composite", True, True, True),
    )
    results = {}
    for name, dual, wy, sign19 in configs:
        with variant(dual=dual, wy=wy, sign19=sign19):
            median, samples, output = timed(lambda: sub.custom_kernel(data))
        good, message = check_implementation(data, output)
        results[name] = median
        print(
            f"variant={name} median_ms={median:.6f} samples={samples} "
            f"correct={good} {message}",
            flush=True,
        )
    baseline = results["baseline"]
    for name in results:
        print(
            f"speedup {name}={baseline / results[name]:.5f}", flush=True
        )


if __name__ == "__main__":
    main()
