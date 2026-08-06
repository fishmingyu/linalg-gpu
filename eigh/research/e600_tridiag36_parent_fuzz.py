"""E600: strict parent A/B and multi-seed screen for E549 step36."""

from __future__ import annotations

import contextlib
from pathlib import Path
import statistics
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import submission as sub
from reference import check_implementation, generate_input
from research.e599_tridiag1024_step_sweep import solve
from utils import clear_l2_cache


ORIGINAL = sub._e549_tridiag_solve1024
SEEDS = tuple(770044 + 104729 * index for index in range(12))


@contextlib.contextmanager
def candidate(enabled: bool):
    sub._e549_tridiag_solve1024 = (
        (lambda matrix: solve(matrix, 36)) if enabled else ORIGINAL
    )
    try:
        yield
    finally:
        sub._e549_tridiag_solve1024 = ORIGINAL


def exact_mask(data: torch.Tensor) -> torch.Tensor:
    _, repeated, _, stats = sub._e094_fused_n1024_route(data)
    dynamic = stats[:, 3] / stats[:, 2].clamp_min(1.0e-30)
    ratio = stats[:, 0] / stats[:, 1].clamp_min(1.0e-30).sqrt()
    dense = (
        (dynamic > 1.0e3)
        & (dynamic < 1.0e6)
        & (ratio.abs() < 0.5)
    )
    clustered = (dynamic < 1.01) & (ratio > 1.0) & ~repeated
    repeated = repeated & ~(dense | clustered)
    return ~(dense | repeated | clustered)


@torch.no_grad()
def parent(data: torch.Tensor, enabled: bool):
    with candidate(enabled):
        return sub.custom_kernel(data)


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
    data = generate_input(60, 1024, 2, 770044, "mixed")
    production_output = parent(data, False)
    candidate_output = parent(data, True)
    print(
        "actual_checks",
        {
            "production": check_implementation(data, production_output),
            "candidate": check_implementation(data, candidate_output),
        },
        flush=True,
    )
    for enabled in (False, True, True, False):
        parent(data, enabled)
    samples = {False: [], True: []}
    savings = []
    for pair in range(24):
        order = (False, True) if pair % 2 == 0 else (True, False)
        pair_times = {}
        for enabled in order:
            value = timed(lambda enabled=enabled: parent(data, enabled))
            samples[enabled].append(value)
            pair_times[enabled] = value
        savings.append(pair_times[False] - pair_times[True])
    print(
        "parent_timing",
        {
            "production_median_ms": statistics.median(samples[False]),
            "candidate_median_ms": statistics.median(samples[True]),
            "paired_saving_median_ms": statistics.median(savings),
            "candidate_faster": sum(value > 0.0 for value in savings),
            "pairs": len(savings),
            "production_samples_ms": samples[False],
            "candidate_samples_ms": samples[True],
            "paired_savings_ms": savings,
        },
        flush=True,
    )

    failures = []
    for seed in SEEDS:
        local_data = generate_input(60, 1024, 2, seed, "mixed")
        exact = local_data[exact_mask(local_data)].contiguous()
        with candidate(True):
            output = sub._e549_owned_exact1024(exact)
        good, message = check_implementation(exact, output)
        print(
            "seed_check",
            {"seed": seed, "batch": exact.shape[0], "good": good,
             "message": message},
            flush=True,
        )
        if not good:
            failures.append((seed, message))
    print("summary", {"passed": len(SEEDS) - len(failures),
                      "total": len(SEEDS), "failures": failures}, flush=True)


if __name__ == "__main__":
    main()
