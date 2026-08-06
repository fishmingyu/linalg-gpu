"""Rotation and exact-fallback audit for E1186's native n768 QR."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch

import submission as sub
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research import e1186_nearrank_native768_complete_qr as experiment


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = experiment.EXPECTED


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def matrix_for(rotation):
    declared = _combine(770005, rotation)
    return generate_input(
        60, 1024, 0, benchmark_input_seed(declared), "nearrank"
    )


@torch.no_grad()
def run(rotation):
    data = matrix_for(rotation)
    with experiment.patched(True):
        raw = sub._nearrank1024_eigh(
            data, low_precision_projector=False, low_precision_sign=True
        )
    raw_checker = list(check_implementation(data, raw))
    del raw

    calls = []
    original_eigh = torch.linalg.eigh

    def logged(matrix, *args, **kwargs):
        calls.append(list(matrix.shape))
        return original_eigh(matrix, *args, **kwargs)

    torch.linalg.eigh = logged
    try:
        output = experiment.parent(data, True)
    finally:
        torch.linalg.eigh = original_eigh
    checker = list(check_implementation(data, output))
    exact1024 = [shape for shape in calls if shape[-2:] == [1024, 1024]]
    return {
        "rotation": rotation,
        "raw_checker": raw_checker,
        "parent_checker": checker,
        "eigh_calls": calls,
        "exact1024_calls": exact1024,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rotation", type=int, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if digest() != EXPECTED:
        raise RuntimeError(digest())
    rows = []
    for rotation in args.rotation:
        row = run(rotation)
        rows.append(row)
        print(json.dumps(row), flush=True)
    result = {
        "experiment": "E1187 native n768 nearrank rotation audit",
        "submission_sha256": EXPECTED,
        "all_pass": all(
            row["raw_checker"][0]
            and row["parent_checker"][0]
            and not row["exact1024_calls"]
            for row in rows
        ),
        "rows": rows,
        "submission_sha256_at_finish": digest(),
    }
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    if not result["all_pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
