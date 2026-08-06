"""E563: robustness/time screen for 2--4 Newton null refinements."""

from __future__ import annotations

import statistics

import torch

import submission as sub
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.e561_nearrank_second_cqr import CANDIDATES, call
from utils import clear_l2_cache


SEEDS = [770005 + offset for offset in (0, 1, 7, 17, 41, 97, 211, 509, 1009, 4093, 8191, 16381)]
SEEDS += [_combine(770005, seed) for seed in (17, 5907, 99173, 20260703)]


@torch.no_grad()
def main():
    for steps in (2, 3, 4):
        name = f"project_newton{steps}"
        candidate = CANDIDATES[name]
        passed = 0
        scores = []
        for declared in SEEDS:
            data = generate_input(60, 1024, 0, benchmark_input_seed(declared), "nearrank")
            output = call(data, candidate, guarded=False)
            torch.cuda.synchronize()
            good, message = check_implementation(data, output)
            passed += good
            scores.append((declared, good, message))
            print(name, declared, good, message, flush=True)
        data = generate_input(60, 1024, 0, benchmark_input_seed(770005), "nearrank")
        function = lambda: call(data, candidate)
        function()
        torch.cuda.synchronize()
        times = []
        for _ in range(10):
            clear_l2_cache()
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record(); function(); end.record(); end.synchronize()
            times.append(start.elapsed_time(end))
        print(name, f"passed={passed}/{len(SEEDS)} median={statistics.median(times):.4f}", times, flush=True)


if __name__ == "__main__":
    main()
