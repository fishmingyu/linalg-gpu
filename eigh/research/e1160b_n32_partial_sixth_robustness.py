"""E1160b: robustness audit for shortened sixth-sweep n32 Jacobi variants."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import torch

import reference
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.e1160_n32_partial_sixth import EXPECTED, parent


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results/e1160b_n32_partial_sixth_robustness.json"
VARIANTS = (None, 10, 12)
ROTATIONS = (17, 5907, 99173, 20260703, 314159, 271828)


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def specifications():
    specs = []
    for declared in (43214, 53124):
        specs.append((f"dense_seed_{declared}", 20, 1, declared, "dense"))
        for rotation in ROTATIONS:
            rotated = _combine(declared, rotation)
            specs.append((f"dense_seed_{declared}_rot_{rotation}", 20, 1, rotated, "dense"))
    common = (
        ("dense", 1),
        ("dense", 2),
        ("dense", 4),
        ("spectrum", 4),
        ("psd", 2),
        ("rankdef", 0),
        ("nearrank", 0),
        ("repeated", 0),
        ("clustered", 0),
        ("diagonal", 0),
        ("band", 0),
        ("rowscale", 0),
        ("mixed", 2),
    )
    for case_index, (case, cond) in enumerate(common):
        for seed in (116000 + case_index, 216000 + case_index):
            specs.append((f"{case}_cond{cond}_seed{seed}", 20, cond, seed, case))
    for case_index, case in enumerate(sorted(reference._LAPACK_CASE_TYPES)):
        seed = 316000 + case_index
        specs.append((f"{case}_seed{seed}", 20, 0, seed, case))
    return specs


@torch.no_grad()
def main():
    if digest() != EXPECTED:
        raise RuntimeError(digest())
    rows = []
    for label, batch, cond, declared, case in specifications():
        data = generate_input(batch, 32, cond, benchmark_input_seed(declared), case)
        for rounds in VARIANTS:
            output = parent(data, rounds)
            checker = list(check_implementation(data, output))
            del output
            row = {
                "label": label,
                "rounds": "baseline" if rounds is None else rounds,
                "checker": checker,
            }
            rows.append(row)
            if not checker[0]:
                print("FAIL", row, flush=True)
        del data
    summary = {}
    for rounds in VARIANTS:
        key = "baseline" if rounds is None else str(rounds)
        selected = [row for row in rows if str(row["rounds"]) == key]
        summary[key] = {
            "passed": sum(bool(row["checker"][0]) for row in selected),
            "total": len(selected),
        }
    result = {
        "experiment": "E1160b n32 sixth-sweep robustness",
        "submission_sha256": EXPECTED,
        "summary": summary,
        "rows": rows,
        "submission_sha256_at_finish": digest(),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
