"""Alternating same-process parent A/B for the robust E544 candidate."""

from __future__ import annotations

import statistics

import torch

import submission as production
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
import research.e542_mixed1024_tri_polar as candidate
from utils import clear_l2_cache


@torch.no_grad()
def proposed(data):
    _, repeated, _, stats = production._e094_fused_n1024_route(data)
    return candidate.candidate(data, repeated, stats)


def elapsed(function):
    clear_l2_cache()
    begin = torch.cuda.Event(True)
    end = torch.cuda.Event(True)
    begin.record()
    output = function()
    end.record()
    end.synchronize()
    value = begin.elapsed_time(end)
    del output
    return value


@torch.no_grad()
def main():
    candidate.POLAR_PRECISION = "high"
    candidate.TRI_STEPS = 42
    candidate.POLAR_STEPS = 2
    data = generate_input(
        60, 1024, 2, benchmark_input_seed(770002), "mixed"
    )
    for _ in range(4):
        production.custom_kernel(data)
        proposed(data)
    torch.cuda.synchronize()
    samples = {"production": [], "candidate": []}
    deltas = []
    for pair in range(20):
        order = (
            ("production", lambda: production.custom_kernel(data)),
            ("candidate", lambda: proposed(data)),
        )
        if pair & 1:
            order = tuple(reversed(order))
        local = {}
        for name, function in order:
            local[name] = elapsed(function)
            samples[name].append(local[name])
        deltas.append(local["candidate"] - local["production"])
    for name in samples:
        print(
            f"{name} median={statistics.median(samples[name]):.4f} "
            f"samples={samples[name]}",
            flush=True,
        )
    print(
        f"paired_delta_median={statistics.median(deltas):.4f} "
        f"candidate_faster={sum(delta < 0 for delta in deltas)}/20",
        flush=True,
    )
    output = proposed(data)
    print(f"check={check_implementation(data, output)}", flush=True)


if __name__ == "__main__":
    main()
