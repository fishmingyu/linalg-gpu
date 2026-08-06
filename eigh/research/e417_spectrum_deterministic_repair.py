"""Branch-free deterministic repair for the mixed512 spectrum specialist."""

from __future__ import annotations

import statistics

import torch

from eval import _combine
from reference import check_implementation, generate_input
import submission as sub
from research.benchmark_inputs import benchmark_input_seed
from research.e413_spectrum_finish_fuzz import GLOBAL_SEEDS
from utils import clear_l2_cache


@torch.no_grad()
def repaired(
    data: torch.Tensor,
    *,
    half_width: int,
    global_newton: bool,
):
    vectors, values = sub._e211_mixed_spectrum512(data)
    n = data.shape[-1]
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    try:
        if global_newton:
            gram = vectors.mT @ vectors
            gram.mul_(-0.5)
            gram.diagonal(dim1=-2, dim2=-1).add_(1.5)
            vectors = vectors @ gram

        begin = n // 2 - half_width
        end = n // 2 + half_width
        selected = vectors[:, :, begin:end]
        local = selected.mT @ (data @ selected)
        local_values, rotation = torch.linalg.eigh(local)
        vectors = vectors.clone()
        values = values.clone()
        vectors[:, :, begin:end] = selected @ rotation
        values[:, begin:end] = local_values
    finally:
        torch.set_float32_matmul_precision(previous)
    return vectors, values


def spectrum_group(seed: int):
    whole = generate_input(640, 512, 2, seed, "mixed")
    return whole[sub.mixed_profile_masks(whole)["spectrum"]].contiguous()


@torch.no_grad()
def timed(function, repeats: int = 7):
    for _ in range(2):
        output = function()
        del output
    torch.cuda.synchronize()
    samples = []
    for _ in range(repeats):
        clear_l2_cache()
        begin = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        begin.record()
        output = function()
        end.record()
        end.synchronize()
        samples.append(begin.elapsed_time(end))
        del output
    return statistics.median(samples), samples


def main() -> None:
    configurations = (
        (8, False),
        (16, False),
        (32, False),
        (8, True),
        (16, True),
        (32, True),
    )
    actual = spectrum_group(benchmark_input_seed(770001))
    for configuration in configurations:
        width, newton = configuration
        function = lambda: repaired(
            actual, half_width=width, global_newton=newton
        )
        median, samples = timed(function)
        output = function()
        print(
            "actual",
            configuration,
            median,
            samples,
            check_implementation(actual, output),
            flush=True,
        )

    candidate_configurations = ((8, True), (16, True), (32, True))
    failures = {configuration: 0 for configuration in candidate_configurations}
    for global_seed in GLOBAL_SEEDS:
        seed = benchmark_input_seed(_combine(770001, global_seed))
        matrix = spectrum_group(seed)
        for configuration in candidate_configurations:
            width, newton = configuration
            output = repaired(
                matrix, half_width=width, global_newton=newton
            )
            good, message = check_implementation(matrix, output)
            failures[configuration] += int(not good)
            print(
                "rotation",
                global_seed,
                configuration,
                good,
                message,
                flush=True,
            )
    print("summary", failures, flush=True)


if __name__ == "__main__":
    main()
