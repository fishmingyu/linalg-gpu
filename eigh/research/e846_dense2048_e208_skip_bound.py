"""Perfect-deletion bound for the underfilled batch64 direct-n256 leaf work."""

from __future__ import annotations

import contextlib
import json
from pathlib import Path
import statistics

import torch

from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research import e846_dense2048_recursive_profile as profile


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results/e846_dense2048_e208_skip_bound.json"
sub = profile.sub
ORIGINAL = sub._e208_dense1024_leaf_eigh
CACHE = {}


@contextlib.contextmanager
def patched(capture=False, skip=False):
    def wrapped(*args, **kwargs):
        if skip:
            return CACHE["output"]
        output = ORIGINAL(*args, **kwargs)
        if capture:
            CACHE["output"] = output
        return output
    sub._e208_dense1024_leaf_eigh = wrapped
    try:
        yield
    finally:
        sub._e208_dense1024_leaf_eigh = ORIGINAL


@torch.no_grad()
def run(data, *, capture=False, skip=False):
    with patched(capture=capture, skip=skip):
        return sub.custom_kernel(data)


@torch.no_grad()
def main():
    environment = profile.environment("start")
    data = generate_input(
        8, 2048, 1, benchmark_input_seed(224466), "dense"
    )
    output = run(data, capture=True)
    checker = list(check_implementation(data, output))
    baseline = lambda: sub.custom_kernel(data)
    candidate = lambda: run(data, skip=True)
    for function in (baseline, candidate) * 4:
        local = function()
        del local
    savings, aa, bb = [], [], []
    for index in range(12):
        values = [
            profile.elapsed(baseline),
            profile.elapsed(candidate),
            profile.elapsed(candidate),
            profile.elapsed(baseline),
        ]
        old = 0.5 * (values[0] + values[3])
        new = 0.5 * (values[1] + values[2])
        aa.append(old); bb.append(new); savings.append(old - new)
        print(index, values, savings[-1], flush=True)
    result = {
        "experiment": "E846 perfect deletion batch64 direct-n256 leaf",
        "source_sha256": profile.EXPECTED_HASH,
        "device": environment,
        "checker": checker,
        "grid": {
            "reduce_ctas": 64,
            "solve_ctas": 64,
            "repair_cluster4_ctas": 256,
            "sm_count": environment["sm_count"],
        },
        "timing": {
            "baseline_median_ms": statistics.median(aa),
            "perfect_skip_median_ms": statistics.median(bb),
            "paired_saving_median_ms": statistics.median(savings),
            "positive_pairs": sum(value > 0 for value in savings),
            "paired_savings_ms": savings,
        },
        "gate_ms": profile.SAVING_GATE_MS,
        "gate_passed": statistics.median(savings) >= profile.SAVING_GATE_MS,
        "submission_modified": False,
        "environment_finish": profile.environment("finish"),
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
