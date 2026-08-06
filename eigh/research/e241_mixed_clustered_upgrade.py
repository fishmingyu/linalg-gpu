"""Use the guarded compact-QR clustered solver inside mixed512."""

from __future__ import annotations

from contextlib import contextmanager
from functools import lru_cache
import statistics

import torch

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


@lru_cache(maxsize=1)
def solve23_kernel():
    name = "research_n320_steps23_cluster_upgrade"
    source = (
        sub._e147_solve320_source()
        .replace("step < 22", "step < 23")
        .replace(sub._E147_SOLVE320_NAME, name)
    )
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source, name), name)


@contextmanager
def upgraded():
    old_clustered = sub.clustered_eigh_512
    old_solve = sub._e147_solve320_kernel
    try:
        sub.clustered_eigh_512 = sub._clustered512_eigh_qr
        kernel = solve23_kernel()
        sub._e147_solve320_kernel = lambda: kernel
        yield
    finally:
        sub.clustered_eigh_512 = old_clustered
        sub._e147_solve320_kernel = old_solve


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
    actual = generate_input(
        640, 512, 2, benchmark_input_seed(770001), "mixed"
    )
    cluster = actual[sub.mixed_profile_masks(actual)["clustered"]].contiguous()
    for name, function in (
        ("old", lambda: sub.clustered_eigh_512(cluster)),
        ("compact_guarded", lambda: sub._clustered512_eigh_qr(cluster)),
    ):
        median, samples, output = timed(function)
        good, message = check_implementation(cluster, output)
        print(
            f"subgroup={name} batch={cluster.shape[0]} ms={median:.6f} "
            f"samples={samples} correct={good} {message}",
            flush=True,
        )

    for declared_seed in (
        17,
        5907,
        99173,
        20260703,
        314159,
        675891,
        1234567,
        9876543,
    ):
        matrix = generate_input(
            640, 512, 2, benchmark_input_seed(declared_seed), "mixed"
        )
        with upgraded():
            output = sub.custom_kernel(matrix)
        good, message = check_implementation(matrix, output)
        print(
            f"seed={declared_seed} upgraded_correct={good} {message}",
            flush=True,
        )

    baseline_ms, baseline_samples, baseline_output = timed(
        lambda: sub.custom_kernel(actual)
    )
    with upgraded():
        candidate_ms, candidate_samples, candidate_output = timed(
            lambda: sub.custom_kernel(actual)
        )
    baseline_good, baseline_message = check_implementation(
        actual, baseline_output
    )
    candidate_good, candidate_message = check_implementation(
        actual, candidate_output
    )
    print(
        f"baseline_ms={baseline_ms:.6f} samples={baseline_samples} "
        f"correct={baseline_good} {baseline_message}",
        flush=True,
    )
    print(
        f"candidate_ms={candidate_ms:.6f} "
        f"speedup={baseline_ms / candidate_ms:.5f} "
        f"samples={candidate_samples} correct={candidate_good} "
        f"{candidate_message}",
        flush=True,
    )


if __name__ == "__main__":
    main()
