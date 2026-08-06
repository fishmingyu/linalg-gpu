"""Correctness/timing ablation for dense512's inner n320 Newton step."""

from __future__ import annotations

import statistics

import torch

from reference import check_implementation, generate_input
from research.profile_dense512_split import run
from utils import clear_l2_cache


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
def solve(data: torch.Tensor, inner_newton: bool, outer_steps: int = 1):
    vectors, values, _ = run(
        data,
        inner_newton=inner_newton,
        outer_newton_steps=outer_steps,
    )
    return vectors, values


@torch.no_grad()
def main():
    data = generate_input(640, 512, 2, 1071, "dense")
    for inner_newton, outer_steps in ((True, 1), (False, 1), (False, 2), (False, 3)):
        median, samples, output = timed(
            lambda inner_newton=inner_newton, outer_steps=outer_steps: solve(
                data, inner_newton, outer_steps
            )
        )
        good, message = check_implementation(data, output)
        print(
            f"inner_newton={inner_newton} outer_steps={outer_steps} "
            f"median_ms={median:.6f} "
            f"samples={samples} correct={good} {message}",
            flush=True,
        )
    for seed in (59, 5949, 99215, 20260745, 314201, 675933):
        matrix = generate_input(640, 512, 2, seed, "dense")
        output = solve(matrix, False, 2)
        good, message = check_implementation(matrix, output)
        print(
            f"seed={seed} no_inner_correct={good} {message}", flush=True
        )
    for cond in (1, 2, 3, 4):
        for seed in (271828, 1618033, 42424242):
            matrix = generate_input(96, 512, cond, seed, "dense")
            output = solve(matrix, False, 2)
            good, message = check_implementation(matrix, output)
            print(
                f"cond={cond} seed={seed} no_inner_correct={good} "
                f"{message}",
                flush=True,
            )


if __name__ == "__main__":
    main()
