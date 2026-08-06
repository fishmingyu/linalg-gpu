"""Parent economics and seed fuzz for lowrank child checkpoint candidates."""

from __future__ import annotations

from contextlib import contextmanager
import statistics

import torch

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.e221_lowrank512_ablations import CHILD
from utils import clear_l2_cache


@contextmanager
def policy(config):
    original = sub._e212_mixed_lowrank_child_split
    if config is not None:
        sign_steps, cqr_steps = config
        sub._e212_mixed_lowrank_child_split = lambda data: CHILD(
            data,
            sign_steps=sign_steps,
            operator_squarings=2,
            cqr_steps=cqr_steps,
        )
    try:
        yield
    finally:
        sub._e212_mixed_lowrank_child_split = original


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
    configs = (("baseline", None), ("cqr2", (5, 2)), ("sign4_cqr2", (4, 2)))
    for name, config in configs:
        with policy(config):
            ms, samples, output = timed(lambda: sub.custom_kernel(data))
        good, message = check_implementation(data, output)
        print(
            f"parent={name:10s} config={config} median_ms={ms:.6f} "
            f"samples={samples} correct={good} {message}",
            flush=True,
        )

    seeds = (17, 5907, 99173, 20260703, 314159, 675891,
             770001, 1234567, 998244353, 42424242, 8675309, 27182818)
    for name, config in configs[1:]:
        failures = 0
        for declared in seeds:
            seed = benchmark_input_seed(declared)
            matrix = generate_input(640, 512, 2, seed, "mixed")
            with policy(config):
                output = sub.custom_kernel(matrix)
            good, message = check_implementation(matrix, output)
            print(
                f"fuzz={name:10s} declared={declared} actual={seed} "
                f"correct={good} {message}",
                flush=True,
            )
            failures += int(not good)
        print(f"fuzz_summary {name} failures={failures}/{len(seeds)}")


if __name__ == "__main__":
    main()
