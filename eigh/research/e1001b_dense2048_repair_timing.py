"""E1001b: paired timing of the only numerically promising local repair."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import statistics
import time

import torch

from reference import generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.e1001b_dense2048_repair_screen import patched, repaired
from utils import clear_l2_cache
import submission as sub


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "8587238fe657d667b9e51467516fd6c2a38706a6cae3080309b3d44b566e0b58"
OUTPUT = ROOT / "results/e1001b_dense2048_repair_timing_8587238f.json"


def elapsed(fn):
    clear_l2_cache()
    torch.cuda.synchronize()
    begin = time.perf_counter_ns()
    output = fn()
    torch.cuda.synchronize()
    duration = (time.perf_counter_ns() - begin) / 1.0e6
    del output
    return duration


def paired(functions: dict, pairs: int = 20):
    for label in ("current", "repair", "repair", "current"):
        output = functions[label]()
        del output
    torch.cuda.synchronize()
    samples = {label: [] for label in functions}
    savings = []
    for pair in range(pairs):
        order = tuple(functions)
        if pair & 1:
            order = tuple(reversed(order))
        local = {}
        for label in order:
            local[label] = elapsed(functions[label])
            samples[label].append(local[label])
        savings.append(local["current"] - local["repair"])
    return {
        "pairs": pairs,
        "median_ms": {
            label: statistics.median(values)
            for label, values in samples.items()
        },
        "repair_overhead_median_ms": -statistics.median(savings),
        "repair_wins": sum(value > 0 for value in savings),
        "samples_ms": samples,
        "current_minus_repair_ms": savings,
    }


@torch.no_grad()
def main():
    digest = hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()
    if digest != EXPECTED:
        raise RuntimeError(f"source drift: {digest}")
    data = generate_input(
        8, 2048, 1, benchmark_input_seed(224466), "dense"
    )
    original = sub._e1001_late_high_invsqrt_cqr
    captured = []

    def capture(matrix):
        captured.append(matrix.detach().clone())
        return original(matrix)

    sub._e1001_late_high_invsqrt_cqr = capture
    try:
        output = sub.custom_kernel(data)
        del output
        torch.cuda.synchronize()
    finally:
        sub._e1001_late_high_invsqrt_cqr = original
    if len(captured) != 1:
        raise RuntimeError(f"capture count {len(captured)}")
    high = captured[0]

    stage = paired(
        {
            "current": lambda: original(high),
            "repair": lambda: repaired(high, "output_newton_high"),
        }
    )

    def parent(mode):
        with patched(mode):
            return sub.custom_kernel(data)

    parent_result = paired(
        {
            "current": lambda: parent("current"),
            "repair": lambda: parent("output_newton_high"),
        }
    )
    result = {
        "source_sha256": digest,
        "repair": "output_newton_high",
        "stage": stage,
        "parent": parent_result,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
