"""Paired parent A/B for removing one dense1024 root CQR checkpoint."""

from __future__ import annotations

import statistics

import torch

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.e396_dense1024_root_reorth import candidate, skip_final_low_cqr
from utils import clear_l2_cache


def timed(function, repeats=11):
    function()
    torch.cuda.synchronize()
    samples = []
    for _ in range(repeats):
        clear_l2_cache()
        begin = torch.cuda.Event(True)
        end = torch.cuda.Event(True)
        begin.record()
        output = function()
        end.record()
        end.synchronize()
        samples.append(begin.elapsed_time(end))
        del output
    return statistics.median(samples), samples


@torch.no_grad()
def main():
    data = generate_input(
        60, 1024, 2, benchmark_input_seed(75342)
    )
    functions = (
        ("production", lambda: sub._dense_1024_specialized(data)),
        ("one_low_cqr", lambda: candidate(data)),
        ("skip_final_low", lambda: skip_final_low_cqr(data)),
    )
    for name, function in functions:
        try:
            median, samples = timed(function)
            output = function()
            print(
                f"{name} median={median:.4f} samples={samples} "
                f"check={check_implementation(data, output)}",
                flush=True,
            )
        except Exception as error:
            torch.cuda.synchronize()
            print(f"{name} ERROR {type(error).__name__}: {error}", flush=True)


if __name__ == "__main__":
    main()
