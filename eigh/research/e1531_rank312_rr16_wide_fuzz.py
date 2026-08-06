"""E1531: wide robustness screen for E1530 rank312+RR16."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re

from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research import e1530_mixed512_rank312_rr16 as trial


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = trial.EXPECTED
OUTPUT = ROOT / "results/e1531_rank312_rr16_wide_fuzz.json"
ROTATIONS = (
    5, 7, 11, 29, 31, 101, 127, 257, 1021, 7919, 31337, 65536,
    104729, 161803, 999983, 20260704, 42424242, 8675309, 2718281,
    3141592, 9999991, 123456789,
)
SPECS = (
    (16, 1, 32532), (16, 2, 32532), (16, 4, 32532),
    (64, 1, 770001), (64, 2, 770001), (64, 4, 770001),
    (320, 2, 770001), (640, 1, 770001), (640, 4, 770001),
)


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def matrix(batch, cond, declared):
    return generate_input(batch, 512, cond, benchmark_input_seed(declared), "mixed")


def scaled(message):
    values = [float(value) for value in re.findall(r"scaled_eigen_residual=([0-9.eE+-]+)", message)]
    return values[-1] if values else None


def run(data):
    output, calls = trial.audited(data, True, False)
    checker = list(check_implementation(data, output))
    return checker, calls


def main():
    if digest() != EXPECTED:
        raise RuntimeError(digest())
    rows = []
    for rotation in ROTATIONS:
        declared = _combine(770001, rotation)
        data = matrix(640, 2, declared)
        checker, calls = run(data)
        row = {
            "kind": "rotation", "rotation": rotation, "batch": 640,
            "cond": 2, "checker": checker, "exact_calls": calls,
            "scaled_eigen": scaled(checker[1]),
        }
        rows.append(row); print(row, flush=True)
        if not checker[0]:
            break
    if all(row["checker"][0] for row in rows):
        for batch, cond, declared in SPECS:
            data = matrix(batch, cond, declared)
            checker, calls = run(data)
            row = {
                "kind": "shape_cond", "declared": declared, "batch": batch,
                "cond": cond, "checker": checker, "exact_calls": calls,
                "scaled_eigen": scaled(checker[1]),
            }
            rows.append(row); print(row, flush=True)
            if not checker[0]:
                break
    result = {
        "experiment": "E1531 rank312+RR16 wide fuzz",
        "submission_sha256": EXPECTED,
        "rows": rows,
        "worst_scaled_eigen": max(
            (row["scaled_eigen"] for row in rows if row["scaled_eigen"] is not None),
            default=None,
        ),
        "decision": "PASS" if (
            len(rows) == len(ROTATIONS) + len(SPECS)
            and all(row["checker"][0] for row in rows)
        ) else "NO_GO",
        "submission_sha256_at_finish": digest(),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
