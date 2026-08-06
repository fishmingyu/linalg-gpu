"""Expanded parent A/B for E1306's 16-column, four-warp normalization."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import torch

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.e1057_b32_publish_barrier import paired
from research.e1306_normalize_tiling_sweep import ORIGINAL, candidate, patched


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "1486741225c9411a05ddab70ad437f951248459dc765375da1257b6b30f5bed4"
OUTPUT = ROOT / "results/e1307_normalize_w4_parent_ab.json"
CONFIG = (16, 4)


def digest() -> str:
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


@torch.no_grad()
def parent(data: torch.Tensor, enabled: bool):
    with patched(CONFIG if enabled else None):
        return sub.custom_kernel(data)


def difference(left, right):
    return {
        "q_equal": bool(torch.equal(left[0], right[0])),
        "l_equal": bool(torch.equal(left[1], right[1])),
        "q_max_abs": float((left[0] - right[0]).abs().amax()),
        "l_max_abs": float((left[1] - right[1]).abs().amax()),
    }


@torch.no_grad()
def main() -> None:
    if digest() != EXPECTED:
        raise RuntimeError(digest())
    specs = {
        "dense512": (640, 512, 2, 1029, "dense", 24),
        "mixed512": (640, 512, 2, 770001, "mixed", 24),
        "rankdef512": (640, 512, 0, 770003, "rankdef", 24),
        "lapack512": (
            640, 512, 0, 780001, "lapack_dense_even_spectrum", 24
        ),
        "dense1024": (60, 1024, 2, 75342, "dense", 32),
        "nearrank1024": (60, 1024, 0, 770005, "nearrank", 32),
    }
    result = {
        "experiment": "E1307 normalize_columns c16w4 expanded parent A/B",
        "submission_sha256": EXPECTED,
        "config": list(CONFIG),
        "cases": {},
    }
    log_gain = 0.0
    for name, (batch, n, cond, seed, case, pairs) in specs.items():
        data = generate_input(
            batch, n, cond, benchmark_input_seed(seed), case
        )
        base = parent(data, False)
        trial = parent(data, True)
        row = {
            "difference": difference(base, trial),
            "checker": list(check_implementation(data, trial)),
            "timing": None,
        }
        del base, trial
        if row["checker"][0]:
            row["timing"] = paired(
                lambda data=data: parent(data, False),
                lambda data=data: parent(data, True),
                pairs,
            )
            timing = row["timing"]
            log_gain += math.log(
                timing["base_median_ms"] / timing["candidate_median_ms"]
            )
        result["cases"][name] = row
        result["aggregate_log_gain"] = log_gain
        OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
        print(name, json.dumps(row, indent=2), flush=True)
    result["projected_geomean_multiplier"] = math.exp(-log_gain / 13.0)
    result["decision"] = (
        "CONTINUE_ROTATIONS"
        if all(row["checker"][0] for row in result["cases"].values())
        and log_gain >= 0.01
        else "NO_GO"
    )
    result["submission_sha256_at_finish"] = digest()
    result["submission_modified"] = False
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({
        "aggregate_log_gain": log_gain,
        "projected_geomean_multiplier": result["projected_geomean_multiplier"],
        "decision": result["decision"],
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
