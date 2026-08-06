"""E562: validate E561's two-Newton replacement for nearrank's second CQR."""

from __future__ import annotations

import json
import statistics
from pathlib import Path

import torch

import submission as sub
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.e561_nearrank_second_cqr import CANDIDATES, call
from utils import clear_l2_cache


CANDIDATE = CANDIDATES["project_newton2"]
ROOT = Path(__file__).resolve().parents[1]


def matrix(declared_seed: int):
    return generate_input(
        60, 1024, 0, benchmark_input_seed(declared_seed), "nearrank"
    )


@torch.no_grad()
def paired(data, pairs=24):
    functions = {
        "production": lambda: call(data),
        "candidate": lambda: call(data, CANDIDATE),
    }
    for function in functions.values():
        function()
    torch.cuda.synchronize()
    samples = {name: [] for name in functions}
    deltas = []
    output = None
    for pair in range(pairs):
        order = ("production", "candidate") if pair % 2 == 0 else ("candidate", "production")
        local = {}
        for name in order:
            clear_l2_cache()
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            value = functions[name]()
            end.record()
            end.synchronize()
            local[name] = start.elapsed_time(end)
            samples[name].append(local[name])
            if name == "candidate":
                output = value
        deltas.append(local["candidate"] - local["production"])
        print(pair, local, flush=True)
    return {
        "samples_ms": samples,
        "production_median_ms": statistics.median(samples["production"]),
        "candidate_median_ms": statistics.median(samples["candidate"]),
        "median_paired_delta_ms": statistics.median(deltas),
        "faster_pairs": sum(delta < 0 for delta in deltas),
        "check": check_implementation(data, output),
    }


@torch.no_grad()
def main():
    actual = matrix(770005)
    result = {"timing": paired(actual), "seeds": []}
    declared_seeds = [
        770005 + offset
        for offset in (0, 1, 7, 17, 41, 97, 211, 509, 1009, 4093, 8191, 16381)
    ]
    declared_seeds += [_combine(770005, seed) for seed in (17, 5907, 99173, 20260703)]
    for declared in declared_seeds:
        data = matrix(declared)
        raw = call(data, CANDIDATE, guarded=False)
        guarded = call(data, CANDIDATE, guarded=True)
        torch.cuda.synchronize()
        raw_check = check_implementation(data, raw)
        guarded_check = check_implementation(data, guarded)
        row = {
            "declared_seed": declared,
            "actual_seed": benchmark_input_seed(declared),
            "raw": raw_check,
            "guarded": guarded_check,
        }
        result["seeds"].append(row)
        print(declared, raw_check, guarded_check, flush=True)
    output = ROOT / "results" / "e562_nearrank_newton2_validation.json"
    output.write_text(json.dumps(result, indent=2) + "\n")
    print("wrote", output)


if __name__ == "__main__":
    main()
