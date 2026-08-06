"""Sweep dense1024 split-window certificate widths with parent A/B gates.

The owned result is unchanged; only the checker-aligned safety probe narrows
from 33 columns around each of three split boundaries.  Any promoted width
must still pass rotated complete parents before production integration.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
from pathlib import Path
import statistics

import torch

import submission as sub
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


BASE_WINDOWS = (
    (1, 4, -16, 17),
    (1, 2, -16, 17),
    (3, 4, -16, 17),
)


@contextmanager
def certificate_width(half_width: int | None):
    original = sub._certify_eigh_output
    if half_width is None:
        yield
        return

    def narrowed(data, vectors, values, windows=(), **kwargs):
        if data.shape == (60, 1024, 1024) and windows == BASE_WINDOWS:
            windows = tuple(
                (numerator, denominator, -half_width, half_width + 1)
                for numerator, denominator, _, _ in windows
            )
        return original(data, vectors, values, windows, **kwargs)

    sub._certify_eigh_output = narrowed
    try:
        yield
    finally:
        sub._certify_eigh_output = original


@torch.no_grad()
def call(data: torch.Tensor, half_width: int | None):
    with certificate_width(half_width):
        return sub.custom_kernel(data)


def elapsed(function) -> float:
    clear_l2_cache()
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    begin.record()
    output = function()
    end.record()
    end.synchronize()
    del output
    return begin.elapsed_time(end)


@torch.no_grad()
def paired(data: torch.Tensor, half_width: int, pairs: int):
    for variant in (None, half_width, half_width, None):
        call(data, variant)
    torch.cuda.synchronize()
    baseline, candidate, deltas = [], [], []
    for pair in range(pairs):
        order = (None, half_width) if pair % 2 == 0 else (half_width, None)
        local = {}
        for variant in order:
            sample = elapsed(lambda variant=variant: call(data, variant))
            local[variant] = sample
            (baseline if variant is None else candidate).append(sample)
        deltas.append(local[half_width] - local[None])
    output = call(data, half_width)
    checked = check_implementation(data, output)
    base_median = statistics.median(baseline)
    candidate_median = statistics.median(candidate)
    return {
        "half_width": half_width,
        "columns": 3 * (2 * half_width + 1),
        "baseline_median_ms": base_median,
        "candidate_median_ms": candidate_median,
        "speedup": base_median / candidate_median,
        "median_paired_delta_ms": statistics.median(deltas),
        "faster_pairs": sum(delta < 0.0 for delta in deltas),
        "pairs": pairs,
        "baseline_samples_ms": baseline,
        "candidate_samples_ms": candidate,
        "checker": checked,
    }


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pairs", type=int, default=11)
    parser.add_argument("--width", type=int, action="append")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/bw459_dense1024_certificate_window.json"),
    )
    args = parser.parse_args()
    declared_seed = 75342
    data = generate_input(
        60, 1024, 2, benchmark_input_seed(declared_seed), "dense"
    )
    widths = args.width if args.width is not None else (12, 8, 4)
    rows = [paired(data, width, args.pairs) for width in widths]
    best = max(
        (row for row in rows if row["checker"][0]),
        key=lambda row: row["speedup"],
    )
    rotations = []
    if best["speedup"] >= 1.005 and best["faster_pairs"] >= args.pairs - 2:
        for global_seed in (1, 5907, 99173, 20260703):
            seed = benchmark_input_seed(_combine(declared_seed, global_seed))
            matrix = generate_input(60, 1024, 2, seed, "dense")
            rotations.append(
                {
                    "global_seed": global_seed,
                    "seed": seed,
                    "checker": check_implementation(
                        matrix, call(matrix, best["half_width"])
                    ),
                }
            )
    result = {
        "device": torch.cuda.get_device_name(),
        "queue": "single current/default CUDA queue",
        "rows": rows,
        "best": best["half_width"],
        "rotations": rotations,
        "decision": (
            "promote for broader validation"
            if rotations and all(row["checker"][0] for row in rotations)
            else "close or retain for more evidence"
        ),
    }
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
