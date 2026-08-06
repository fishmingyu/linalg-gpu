"""Paired complete-parent A/B for cholesky versus cholesky_ex."""

from __future__ import annotations

import statistics

import torch

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


@torch.no_grad()
def baseline_cqr(matrix: torch.Tensor, **kwargs):
    return sub.cholesky_orthonormalize(matrix, **kwargs)


@torch.no_grad()
def main() -> None:
    data = generate_input(8, 2048, 1, benchmark_input_seed(224466), "dense")
    candidate = sub._large_cholesky_orthonormalize1024_ex
    functions = {"baseline": baseline_cqr, "candidate": candidate}
    samples = {name: [] for name in functions}

    for function in functions.values():
        sub._large_cholesky_orthonormalize1024_ex = function
        sub.custom_kernel(data)
    torch.cuda.synchronize()

    for repeat in range(20):
        order = ("baseline", "candidate") if repeat % 2 == 0 else ("candidate", "baseline")
        for name in order:
            sub._large_cholesky_orthonormalize1024_ex = functions[name]
            clear_l2_cache()
            begin = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            begin.record()
            output = sub.custom_kernel(data)
            end.record()
            end.synchronize()
            samples[name].append(begin.elapsed_time(end))
            if repeat == 0:
                good, message = check_implementation(data, output)
                print(f"check {name} correct={good} {message}")

    sub._large_cholesky_orthonormalize1024_ex = candidate
    for name, values in samples.items():
        print(
            f"{name:9s} median_ms={statistics.median(values):.6f} "
            f"mean_ms={statistics.fmean(values):.6f} samples={values}",
            flush=True,
        )


if __name__ == "__main__":
    main()
