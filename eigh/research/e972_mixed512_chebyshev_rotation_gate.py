"""E972: extended rotation/fallback gate for E971 two-apply schedule."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import torch

import submission as sub
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.e971_mixed512_chebyshev_refinement_schedule import patched


ROOT = Path(__file__).resolve().parents[1]
EXPECTED_HASH = "bad6f6e3da4ff4d71bbcea4aaf3063f695f78b45429f917bfb1194ecec34e1d4"
OUTPUT = ROOT / "results/e972_mixed512_chebyshev_rotations_bad6f6e3.json"


def source_hash():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def matrix_for(rotation):
    declared = 770001 if rotation is None else _combine(770001, rotation)
    return generate_input(640, 512, 2, benchmark_input_seed(declared), "mixed")


@torch.no_grad()
def parent(matrix, candidate):
    full512 = []
    original_eigh = torch.linalg.eigh
    def traced(value, *args, **kwargs):
        if value.ndim == 3 and value.shape[-2:] == (512, 512):
            full512.append(list(value.shape))
        return original_eigh(value, *args, **kwargs)
    torch.linalg.eigh = traced
    try:
        with patched("two_apply_cqr" if candidate else None):
            output = sub.custom_kernel(matrix)
            torch.cuda.synchronize()
    finally:
        torch.linalg.eigh = original_eigh
    return output, full512


def main():
    observed = source_hash()
    if observed != EXPECTED_HASH:
        raise RuntimeError(f"source drift: {observed}")
    rows = []
    for rotation in (
        None, 17, 5907, 99173, 20260703, 0, 1, 2,
        3, 7, 15, 42, 123, 1729, 8675309,
    ):
        matrix = matrix_for(rotation)
        baseline, baseline_fallbacks = parent(matrix, False)
        output, fallbacks = parent(matrix, True)
        base_checker = list(check_implementation(matrix, baseline))
        checker = list(check_implementation(matrix, output))
        row = {
            "rotation": rotation,
            "base_checker": base_checker,
            "checker": checker,
            "base_full512_fallbacks": baseline_fallbacks,
            "candidate_full512_fallbacks": fallbacks,
            "fallback_parity": baseline_fallbacks == fallbacks,
        }
        rows.append(row)
        print(row, flush=True)
        if not base_checker[0] or not checker[0] or not row["fallback_parity"]:
            break
    result = {
        "experiment": "E972 mixed512 Chebyshev rotation gate",
        "submission_sha256": observed,
        "candidate": "degree32 two_apply_cqr",
        "cases": rows,
        "decision": "PROMOTE" if len(rows) == 15 and all(
            row["base_checker"][0] and row["checker"][0] and row["fallback_parity"]
            for row in rows
        ) else "NO_GO",
        "submission_sha256_at_finish": source_hash(),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
