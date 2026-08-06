"""E1064: source-locked current profile for the three scored n1024 routes."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import statistics

import torch

import submission as sub
from reference import generate_input
from research.benchmark_inputs import benchmark_input_seed
from research import e910_shared_n1024_profile as profiler


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "3e216664bd27f3109e14bbc0d2aec2879be2702a13054fcb4ec5cefb781e93a9"
OUTPUT = ROOT / "results/e1064_shared_n1024_profile.json"

profiler.NAMES = tuple(dict.fromkeys(profiler.NAMES + (
    "_lowrank_geometric352_eigh",
    "_e209_geometric_magnitude_split_n352",
    "_e202_n352_symmetric_sign",
    "_e202_n352_cqr176",
    "owned_eigh_n352",
    "dense_to_band32",
    "_e150_band32_to_tridiagonal_n352",
    "tridiag_twisted352",
    "band32_backtransform_n352",
    "dense_panel_backtransform",
    "_merge_geometric352_output",
    "_certify_geometric_output",
)))


@torch.no_grad()
def main():
    digest = hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()
    if digest != EXPECTED:
        raise RuntimeError(f"source drift: {digest}")
    cases = {
        "dense1024": generate_input(
            60, 1024, 2, benchmark_input_seed(75342), "dense"
        ),
        "nearrank1024": generate_input(
            60, 1024, 0, benchmark_input_seed(770005), "nearrank"
        ),
        "geometric1024": generate_input(
            60, 1024, 0, benchmark_input_seed(780007),
            "lapack_dense_geometric_spectrum",
        ),
    }
    result = {
        "experiment": "E1064 shared n1024 current nested profile",
        "submission_sha256": digest,
        "cases": {},
    }
    for name, data in cases.items():
        sub.custom_kernel(data)
        torch.cuda.synchronize()
        samples = [
            profiler.elapsed(lambda data=data: sub.custom_kernel(data))
            for _ in range(9)
        ]
        nested = profiler.nested(data)
        result["cases"][name] = {
            "parent_samples_ms": samples,
            "parent_median_ms": statistics.median(samples),
            "nested": nested,
        }
        top = [
            (row["name"], row["shape"], row["milliseconds"])
            for row in nested["calls"] if row["depth"] <= 2
        ]
        print(name, statistics.median(samples), top, flush=True)
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
