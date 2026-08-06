"""Fuse the mixed-dense range CQR into its following complete Householder QR."""

from __future__ import annotations

from contextlib import contextmanager
import statistics

import torch

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


BASE_DENSE = sub.mixed_dense_fast


@contextmanager
def range_policy(policy: str):
    original = sub.cholesky_orthonormalize

    def replacement(matrix: torch.Tensor, **kwargs):
        if policy == "skip":
            return matrix
        if policy == "normalize":
            return sub.normalize_columns_(matrix)
        return original(matrix, **kwargs)

    sub.cholesky_orthonormalize = replacement
    try:
        yield
    finally:
        sub.cholesky_orthonormalize = original


@torch.no_grad()
def dense_candidate(data: torch.Tensor, policy: str):
    with range_policy(policy):
        return BASE_DENSE(data)


@contextmanager
def dense_solver_policy(policy: str):
    original = sub.mixed_dense_fast
    sub.mixed_dense_fast = lambda data, **_: dense_candidate(data, policy)
    try:
        yield
    finally:
        sub.mixed_dense_fast = original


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
    masks = sub.mixed_profile_masks(data)
    dense = data[masks["dense"]].contiguous()
    print(f"dense_count={dense.shape[0]}")

    passing = []
    for policy in ("baseline", "skip", "normalize"):
        function = (
            (lambda: BASE_DENSE(dense))
            if policy == "baseline"
            else (lambda policy=policy: dense_candidate(dense, policy))
        )
        try:
            median, samples, output = timed(function)
            good, message = check_implementation(dense, output)
            print(
                f"subgroup policy={policy:9s} median_ms={median:.6f} "
                f"samples={samples} correct={good} {message}",
                flush=True,
            )
            if good:
                passing.append(policy)
        except Exception as error:
            print(f"subgroup policy={policy:9s} error={type(error).__name__}: {error}")

    for policy in passing:
        if policy == "baseline":
            continue
        with dense_solver_policy(policy):
            median, samples, output = timed(lambda: sub.custom_kernel(data), repeats=7)
        good, message = check_implementation(data, output)
        print(
            f"parent policy={policy:9s} median_ms={median:.6f} samples={samples} "
            f"correct={good} {message}",
            flush=True,
        )


if __name__ == "__main__":
    main()
