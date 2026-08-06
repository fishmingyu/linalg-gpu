"""E1126: route-local robustness audit for dense2048 POTRF256 TF32x1."""

import hashlib
import json
from pathlib import Path

import torch

import submission as sub
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research import e1125_potrf256_tf32x1_screen as x1


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = x1.EXPECTED
OUTPUT = ROOT / "results/e1126_dense2048_potrf_x1_audit.json"
ROTATIONS = (17, 5907, 99173, 20260703, 271828, 314159, 3, 42, 123, 1729)


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def matrix_for(rotation=None):
    declared = 224466 if rotation is None else _combine(224466, rotation)
    return generate_input(
        8, 2048, 1, benchmark_input_seed(declared), "dense"
    ), declared


@torch.no_grad()
def candidate_with_exact_count(data):
    original = torch.linalg.eigh
    calls = []

    def counted(matrix, *args, **kwargs):
        calls.append(tuple(matrix.shape))
        return original(matrix, *args, **kwargs)

    torch.linalg.eigh = counted
    try:
        output = x1.parent(data, True)
    finally:
        torch.linalg.eigh = original
    return output, calls


@torch.no_grad()
def main():
    if digest() != EXPECTED:
        raise RuntimeError(digest())
    rows = []
    for rotation in (None,) + ROTATIONS:
        data, declared = matrix_for(rotation)
        output, exact_calls = candidate_with_exact_count(data)
        checker = list(check_implementation(data, output))
        row = {
            "rotation": rotation,
            "declared_seed": declared,
            "checker": checker,
            "exact_calls": exact_calls,
            "q_finite": bool(torch.isfinite(output[0]).all()),
            "l_finite": bool(torch.isfinite(output[1]).all()),
        }
        rows.append(row)
        print(row, flush=True)
        del data, output
    base, _ = matrix_for()
    timing = x1.paired(
        lambda: x1.parent(base, False),
        lambda: x1.parent(base, True),
        24,
    )
    result = {
        "experiment": "E1126 dense2048 POTRF256 TF32x1 audit",
        "submission_sha256": EXPECTED,
        "rows": rows,
        "timing": timing,
        "promote": (
            all(row["checker"][0] for row in rows)
            and all(not row["exact_calls"] for row in rows)
            and timing["paired_saving_median_ms"] >= 0.20
            and timing["wins"] >= 20
        ),
        "submission_sha256_at_finish": digest(),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
