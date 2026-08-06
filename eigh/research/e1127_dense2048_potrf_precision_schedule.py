"""E1127: identify the POTRF256 calls that require TF32x3 in dense2048."""

from contextlib import contextmanager
import hashlib
import json
from pathlib import Path

import torch

from reference import check_implementation
from research import e1125_potrf256_tf32x1_screen as x1
from research import e1126_dense2048_potrf_x1_audit as audit
import submission as sub


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = x1.EXPECTED
OUTPUT = ROOT / "results/e1127_dense2048_potrf_precision_schedule.json"
ORIGINAL = sub._e084_potrf256_strided


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


@contextmanager
def precision_schedule(x1_calls):
    state = {"call": 0}

    def scheduled(*args, **kwargs):
        index = state["call"]
        state["call"] += 1
        function = x1.potrf if index in x1_calls else ORIGINAL
        return function(*args, **kwargs)

    sub._e084_potrf256_strided = scheduled
    try:
        yield state
    finally:
        sub._e084_potrf256_strided = ORIGINAL


@torch.no_grad()
def run(data, x1_calls):
    original_eigh = torch.linalg.eigh
    exact_calls = []

    def counted(matrix, *args, **kwargs):
        exact_calls.append(tuple(matrix.shape))
        return original_eigh(matrix, *args, **kwargs)

    torch.linalg.eigh = counted
    try:
        with precision_schedule(x1_calls) as state:
            output = sub.custom_kernel(data)
    finally:
        torch.linalg.eigh = original_eigh
    checker = list(check_implementation(data, output))
    return {
        "checker": checker,
        "exact_calls": exact_calls,
        "potrf_calls": state["call"],
        "finite": bool(torch.isfinite(output[0]).all()
                       and torch.isfinite(output[1]).all()),
    }


@torch.no_grad()
def main():
    if digest() != EXPECTED:
        raise RuntimeError(digest())
    data, declared = audit.matrix_for(17)
    all_x1 = frozenset(range(9))
    screens = {}
    baseline = run(data, frozenset())
    screens["all_x3"] = baseline
    print("all_x3", baseline, flush=True)
    all_low = run(data, all_x1)
    screens["all_x1"] = all_low
    print("all_x1", all_low, flush=True)
    survivors = []
    for restored in range(9):
        schedule = all_x1 - {restored}
        row = run(data, schedule)
        screens[f"restore_{restored}"] = row
        if row["checker"][0] and not row["exact_calls"]:
            survivors.append(restored)
        print("restore", restored, row, flush=True)
    result = {
        "experiment": "E1127 dense2048 POTRF precision schedule",
        "submission_sha256": EXPECTED,
        "rotation": 17,
        "declared_seed": declared,
        "screens": screens,
        "single_restore_survivors": survivors,
        "submission_sha256_at_finish": digest(),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
