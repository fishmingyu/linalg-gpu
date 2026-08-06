"""Replace LAPACK-even root generic CQR with the owned n512x256 asset."""

from __future__ import annotations

from contextlib import contextmanager
import statistics

import torch

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


@contextmanager
def owned_root_cqr():
    original = sub.cholesky_orthonormalize
    try:
        # During this homogeneous route the generic symbol is consumed only
        # by the n512x256 root checkpoints and its rank256 complement.
        sub.cholesky_orthonormalize = sub._e084_cholesky_orthonormalize256
        yield
    finally:
        sub.cholesky_orthonormalize = original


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
    baseline_ms, baseline_samples, baseline_output = timed(
        lambda: sub.custom_kernel(data)
    )
    with owned_root_cqr():
        candidate_ms, candidate_samples, candidate_output = timed(
            lambda: sub.custom_kernel(data)
        )
    baseline_good, baseline_message = check_implementation(
        data, baseline_output
    )
    candidate_good, candidate_message = check_implementation(
        data, candidate_output
    )
    print(
        f"baseline_ms={baseline_ms:.6f} samples={baseline_samples} "
        f"correct={baseline_good} {baseline_message}",
        flush=True,
    )
    print(
        f"candidate_ms={candidate_ms:.6f} "
        f"speedup={baseline_ms / candidate_ms:.4f} "
        f"samples={candidate_samples} correct={candidate_good} "
        f"{candidate_message}",
        flush=True,
    )

    for declared_seed in (17, 5907, 99173, 20260703, 314159, 675891):
        matrix = lapack_input(declared_seed)
        with owned_root_cqr():
            output = sub.custom_kernel(matrix)
        good, message = check_implementation(matrix, output)
        print(
            f"seed={declared_seed} correct={good} {message}", flush=True
        )


if __name__ == "__main__":
    main()
