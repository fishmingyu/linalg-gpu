"""E567: multi-seed validation of the second owned/refined n256 CQR."""

from __future__ import annotations

import statistics

import torch

import submission as sub
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.e566_nearrank_trsm256_refine import call
from utils import clear_l2_cache


SEEDS = [770005 + offset for offset in (0, 1, 7, 17, 41, 97, 211, 509, 1009, 4093, 8191, 16381)]
SEEDS += [_combine(770005, seed) for seed in (17, 5907, 99173, 20260703)]


@torch.no_grad()
def main():
    for precision in ("high", "highest"):
        passed = 0
        for declared in SEEDS:
            data = generate_input(60, 1024, 0, benchmark_input_seed(declared), "nearrank")
            raw = call(data, "second", precision, guarded=False)
            guarded = call(data, "second", precision, guarded=True)
            torch.cuda.synchronize()
            raw_check = check_implementation(data, raw)
            guarded_check = check_implementation(data, guarded)
            passed += raw_check[0]
            print(precision, declared, "raw", raw_check, "guarded", guarded_check, flush=True)
        data = generate_input(60, 1024, 0, benchmark_input_seed(770005), "nearrank")
        functions = {
            "production": lambda: sub.custom_kernel(data),
            "candidate": lambda p=precision: call(data, "second", p),
        }
        for function in functions.values(): function()
        torch.cuda.synchronize()
        samples = {name: [] for name in functions}; deltas = []
        for pair in range(20):
            order = ("production", "candidate") if pair % 2 == 0 else ("candidate", "production")
            local = {}
            for name in order:
                clear_l2_cache(); start=torch.cuda.Event(True); end=torch.cuda.Event(True)
                start.record(); functions[name](); end.record(); end.synchronize()
                local[name]=start.elapsed_time(end); samples[name].append(local[name])
            deltas.append(local["candidate"]-local["production"])
        print(
            precision, f"raw_pass={passed}/{len(SEEDS)}",
            "production", statistics.median(samples["production"]),
            "candidate", statistics.median(samples["candidate"]),
            "delta", statistics.median(deltas),
            "faster", sum(delta < 0 for delta in deltas),
            samples, flush=True,
        )


if __name__ == "__main__": main()
