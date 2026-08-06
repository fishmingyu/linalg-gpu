"""E599: sweep E549 tridiagonal iterations while retaining two polar steps."""

from __future__ import annotations

from functools import cache
from pathlib import Path
import statistics
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import submission as sub
from reference import check_implementation, generate_input
from research.e594_band63_chase1024 import exact_input
from utils import clear_l2_cache


@cache
def kernel(steps: int) -> sub.CUDAKernel:
    name = f"research_e599_tridiag_twisted1024_s{steps}"
    source = (
        sub._TRIDIAG_TWISTED512_SOURCE
        .replace("constexpr int N = 512;", "constexpr int N = 1024;")
        .replace("__launch_bounds__(512, 1)", "__launch_bounds__(1024, 1)")
        .replace(
            "for (int step = 0; step < 30; ++step)",
            f"for (int step = 0; step < {steps}; ++step)",
        )
        .replace("tridiag_twisted512", name)
    )
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source, name), name)


@torch.no_grad()
def solve(matrix: torch.Tensor, steps: int):
    batch = matrix.shape[0]
    vectors = torch.empty_like(matrix)
    values = torch.empty((batch, 1024), device=matrix.device)
    workspace = torch.empty_like(matrix)
    kernel(steps).launch(
        (batch, 1, 1),
        (1024, 1, 1),
        (matrix, vectors, values, workspace),
    )
    return vectors, values


def timed(function) -> float:
    clear_l2_cache()
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    begin.record()
    result = function()
    end.record()
    end.synchronize()
    elapsed = float(begin.elapsed_time(end))
    del result
    return elapsed


@torch.no_grad()
def main() -> None:
    exact = exact_input()
    original = sub._e549_tridiag_solve1024
    try:
        for steps in (32, 34, 36, 38, 40, 42):
            sub._e549_tridiag_solve1024 = (
                lambda matrix, steps=steps: solve(matrix, steps)
            )
            for _ in range(2):
                sub._e549_owned_exact1024(exact)
            output = sub._e549_owned_exact1024(exact)
            good, message = check_implementation(exact, output)
            samples = [
                timed(lambda: sub._e549_owned_exact1024(exact))
                for _ in range(8)
            ]
            print(
                {
                    "steps": steps,
                    "good": bool(good),
                    "message": message,
                    "median_exact_ms": statistics.median(samples),
                    "minimum_exact_ms": min(samples),
                    "samples_ms": samples,
                },
                flush=True,
            )
    finally:
        sub._e549_tridiag_solve1024 = original


if __name__ == "__main__":
    main()
