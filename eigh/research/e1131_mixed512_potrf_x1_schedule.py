"""E1131: use TF32x1 for the first two mixed-spectrum CQR checkpoints."""

from contextlib import contextmanager
import hashlib
import json
from pathlib import Path

import torch

import submission as sub
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research import e1125_potrf256_tf32x1_screen as timing_tools


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "802cecc16ab1423bc4a6e106ce0e760c6664712ade4974b5f4cc0229056eb237"
OUTPUT = ROOT / "results/e1131_mixed512_potrf_x1_schedule.json"
ORIGINAL = sub._e084_potrf256_strided
ROTATIONS = (17, 5907, 99173, 20260703, 3, 42, 123, 1729)


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def matrix_for(rotation=None):
    declared = 770001 if rotation is None else _combine(770001, rotation)
    return generate_input(
        640, 512, 2, benchmark_input_seed(declared), "mixed"
    ), declared


@contextmanager
def scheduled(enabled):
    state = {"call": 0}

    def factor(*args, **kwargs):
        index = state["call"]
        state["call"] += 1
        function = sub._dense2048_potrf256_x1 if index < 2 else ORIGINAL
        return function(*args, **kwargs)

    sub._e084_potrf256_strided = factor if enabled else ORIGINAL
    try:
        yield state
    finally:
        sub._e084_potrf256_strided = ORIGINAL


@torch.no_grad()
def parent(data, enabled):
    with scheduled(enabled):
        return sub.custom_kernel(data)


@torch.no_grad()
def checked(data):
    original_eigh = torch.linalg.eigh
    exact_calls = []

    def counted(matrix, *args, **kwargs):
        exact_calls.append(tuple(matrix.shape))
        return original_eigh(matrix, *args, **kwargs)

    torch.linalg.eigh = counted
    try:
        with scheduled(True) as state:
            output = sub.custom_kernel(data)
    finally:
        torch.linalg.eigh = original_eigh
    return {
        "checker": list(check_implementation(data, output)),
        "exact_calls": exact_calls,
        "potrf_calls": state["call"],
    }


@torch.no_grad()
def main():
    if digest() != EXPECTED:
        raise RuntimeError(digest())
    rows = []
    for rotation in (None,) + ROTATIONS:
        data, declared = matrix_for(rotation)
        row = checked(data)
        row.update(rotation=rotation, declared_seed=declared)
        rows.append(row)
        print(row, flush=True)
        if not row["checker"][0] or row["exact_calls"]:
            break
    timing = None
    if len(rows) == 1 + len(ROTATIONS):
        base, _ = matrix_for()
        timing = timing_tools.paired(
            lambda: parent(base, False), lambda: parent(base, True), 20
        )
    result = {
        "experiment": "E1131 mixed512 first-two POTRF TF32x1",
        "submission_sha256": EXPECTED,
        "rows": rows,
        "timing": timing,
        "submission_sha256_at_finish": digest(),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
