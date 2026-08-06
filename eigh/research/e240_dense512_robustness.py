"""Repair the remaining mixed-dense orthogonality tail after n320 step23."""

from __future__ import annotations

from contextlib import contextmanager
from functools import lru_cache
import statistics

import torch

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


@lru_cache(maxsize=None)
def solve_kernel(steps: int):
    name = f"research_n320_robust_steps{steps}"
    source = (
        sub._e147_solve320_source()
        .replace("step < 22", f"step < {steps}")
        .replace(sub._E147_SOLVE320_NAME, name)
    )
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source, name), name)


@contextmanager
def policy(steps: int, *, ieee_newton: bool):
    old_kernel = sub._e147_solve320_kernel
    old_dense = sub.mixed_dense_fast
    kernel = solve_kernel(steps)

    @torch.no_grad()
    def robust_dense(data: torch.Tensor, *, hybrid_solver=None):
        vectors, values = old_dense(data, hybrid_solver=hybrid_solver)
        previous = torch.get_float32_matmul_precision()
        torch.set_float32_matmul_precision("highest")
        eye = torch.eye(512, device=data.device).expand(data.shape[0], -1, -1)
        vectors = 0.5 * vectors @ (
            3.0 * eye - vectors.mT @ vectors
        )
        torch.set_float32_matmul_precision(previous)
        return vectors, values

    try:
        sub._e147_solve320_kernel = lambda: kernel
        if ieee_newton:
            sub.mixed_dense_fast = robust_dense
        yield
    finally:
        sub._e147_solve320_kernel = old_kernel
        sub.mixed_dense_fast = old_dense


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


def worst_profile(data, q):
    eye = torch.eye(512, device=data.device)
    score = (q.mT @ q - eye).abs().sum(dim=1).amax(dim=1)
    worst = int(score.argmax())
    masks = sub.mixed_profile_masks(data)
    profiles = [name for name, mask in masks.items() if bool(mask[worst])]
    return worst, profiles, float(score[worst])


@torch.no_grad()
def main():
    failing = generate_input(
        640, 512, 2, benchmark_input_seed(675891), "mixed"
    )
    for steps in (22, 23, 24, 26, 28):
        for ieee in (False, True):
            with policy(steps, ieee_newton=ieee):
                output = sub.custom_kernel(failing)
            good, message = check_implementation(failing, output)
            worst, profiles, score = worst_profile(failing, output[0])
            print(
                f"failure steps={steps} ieee={ieee} correct={good} "
                f"worst={worst} profiles={profiles} orth_l1={score:.6g} "
                f"{message}",
                flush=True,
            )

    actual = generate_input(
        640, 512, 2, benchmark_input_seed(770001), "mixed"
    )
    for steps, ieee in ((22, False), (23, False), (23, True)):
        with policy(steps, ieee_newton=ieee):
            median, samples, output = timed(lambda: sub.custom_kernel(actual))
        good, message = check_implementation(actual, output)
        print(
            f"timing steps={steps} ieee={ieee} median_ms={median:.6f} "
            f"samples={samples} correct={good} {message}",
            flush=True,
        )


if __name__ == "__main__":
    main()
