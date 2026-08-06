"""E1128: audit eight TF32x1 POTRF calls followed by one TF32x3 call."""

import hashlib
import json
from pathlib import Path

import torch

from reference import check_implementation
from research import e1125_potrf256_tf32x1_screen as x1
from research import e1126_dense2048_potrf_x1_audit as audit
from research import e1127_dense2048_potrf_precision_schedule as schedule
import submission as sub


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = x1.EXPECTED
OUTPUT = ROOT / "results/e1128_dense2048_x1x8_x3_audit.json"
X1_CALLS = frozenset(range(8))


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


@torch.no_grad()
def candidate(data):
    original_eigh = torch.linalg.eigh
    exact_calls = []

    def counted(matrix, *args, **kwargs):
        exact_calls.append(tuple(matrix.shape))
        return original_eigh(matrix, *args, **kwargs)

    torch.linalg.eigh = counted
    try:
        with schedule.precision_schedule(X1_CALLS) as state:
            output = sub.custom_kernel(data)
    finally:
        torch.linalg.eigh = original_eigh
    return output, exact_calls, state["call"]


@torch.no_grad()
def parent(data, enabled):
    if not enabled:
        return sub.custom_kernel(data)
    with schedule.precision_schedule(X1_CALLS):
        return sub.custom_kernel(data)


@torch.no_grad()
def main():
    if digest() != EXPECTED:
        raise RuntimeError(digest())
    rows = []
    for rotation in (None,) + audit.ROTATIONS:
        data, declared = audit.matrix_for(rotation)
        output, exact_calls, potrf_calls = candidate(data)
        row = {
            "rotation": rotation,
            "declared_seed": declared,
            "checker": list(check_implementation(data, output)),
            "exact_calls": exact_calls,
            "potrf_calls": potrf_calls,
            "finite": bool(torch.isfinite(output[0]).all()
                           and torch.isfinite(output[1]).all()),
        }
        rows.append(row)
        print(row, flush=True)
        del data, output
    base, _ = audit.matrix_for()
    timing = x1.paired(
        lambda: parent(base, False), lambda: parent(base, True), 24
    )
    result = {
        "experiment": "E1128 dense2048 eight x1 plus final x3 POTRF",
        "submission_sha256": EXPECTED,
        "x1_calls": sorted(X1_CALLS),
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
