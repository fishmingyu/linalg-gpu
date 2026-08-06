"""Minimal exact-core screen for the step-37 quintic/septic boundary."""

from __future__ import annotations

import json
from pathlib import Path
import statistics
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from research import e710_mixed1024_quintic_polar as q5
from research import e712_mixed1024_tri_step_sweep_quintic as sweep
from research import e719_mixed1024_tri36_septic_polar as q7


sub = q5.sub


@torch.no_grad()
def candidate(matrix: torch.Tensor, order: int):
    previous_solve = sub._e549_tridiag_solve1024
    previous_polar = q5.quintic_polar
    sub._e549_tridiag_solve1024 = lambda local: sweep.tri_solve(local, 37)
    q5.quintic_polar = q5.quintic_polar if order == 5 else q7.septic_polar
    try:
        return q5.candidate_owned(matrix)
    finally:
        q5.quintic_polar = previous_polar
        sub._e549_tridiag_solve1024 = previous_solve


@torch.no_grad()
def main() -> None:
    result = {
        "experiment": "E720 mixed1024 step37 polar-order screen",
        "submission_sha256": q7.EXPECTED_HASH,
        "environment": q7.assert_environment(),
        "variants": {},
    }
    parents = [("actual", q5.matrix_for())]
    parents.extend(
        (f"rotation_{rotation}", q5.matrix_for(rotation))
        for rotation in q5.ROTATIONS
    )
    parents.append(
        (
            "historical_hard_effective_2026792",
            q5.generate_input(60, 1024, 2, 2026792, "mixed"),
        )
    )
    exact_cases = [
        (label, data[q5.profile_masks(data)[3]].contiguous())
        for label, data in parents
    ]
    actual = exact_cases[0][1]
    for order in (5, 7):
        records = []
        safe = True
        for label, data in exact_cases:
            output = candidate(data, order)
            checker = q5.check_implementation(data, output)
            finite = q5.finite(output)
            local_safe = bool(checker[0] and finite)
            records.append(
                {"label": label, "checker": checker, "finite": finite, "safe": local_safe}
            )
            safe = safe and local_safe
            del output
        timing = None
        if safe:
            for _ in range(3):
                output = candidate(actual, order)
                del output
            samples = [
                q7.elapsed(lambda order=order: candidate(actual, order))
                for _ in range(16)
            ]
            timing = {
                "samples_ms": samples,
                "median_ms": statistics.median(samples),
                "minimum_ms": min(samples),
            }
        result["variants"][str(order)] = {
            "safe_six_exact_cases": safe,
            "cases": records,
            "actual_exact_timing": timing,
        }
        print(f"order={order} safe={safe} timing={timing}", flush=True)
    result["submission_sha256_at_finish"] = q7.source_hash()
    if result["submission_sha256_at_finish"] != q7.EXPECTED_HASH:
        raise RuntimeError("submission.py changed during experiment")
    path = ROOT / "results/e720_mixed1024_tri37_polar_screen.json"
    path.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
