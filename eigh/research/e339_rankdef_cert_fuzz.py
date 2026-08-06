"""Fuzz the selected 4-probe, half-width-5 rankdef certificate."""

from __future__ import annotations

import torch

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.e251_rankdef_certificate import certificate_policy


SEEDS = (
    1, 3, 7, 11, 17, 31, 127, 509, 5907, 8191,
    65537, 99173, 314159, 675891, 20260703, 214748364,
)


@torch.no_grad()
def main():
    failures = []
    for cond in (0, 2, 4):
        for seed in SEEDS:
            matrix = generate_input(
                32, 512, cond, benchmark_input_seed(seed), "rankdef"
            )
            with certificate_policy(4, 5):
                output = sub.custom_kernel(matrix)
            good, message = check_implementation(matrix, output)
            print(f"batch=32 cond={cond} seed={seed} good={good} {message}")
            if not good:
                failures.append((32, cond, seed, message))
    for seed in (17, 5907, 99173, 20260703):
        matrix = generate_input(
            640, 512, 0, benchmark_input_seed(seed), "rankdef"
        )
        with certificate_policy(4, 5):
            output = sub.custom_kernel(matrix)
        good, message = check_implementation(matrix, output)
        print(f"batch=640 cond=0 seed={seed} good={good} {message}")
        if not good:
            failures.append((640, 0, seed, message))
    if failures:
        raise RuntimeError(f"failures={failures}")


if __name__ == "__main__":
    main()
