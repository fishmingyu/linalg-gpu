"""E1380: diagnose pre-polar null Gram for adaptive nearrank correction."""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import inspect
import json
from pathlib import Path

import torch

import submission as sub
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "5197280f9c0b6d539243b39509ceca091185c5731f0f3be8fe946018088f6337"
OUTPUT = ROOT / "results/e1380_nearrank_null_polar_risk_diagnostic.json"
ORIGINAL = sub.nearrank1024_qr_candidate
ROTATIONS = (None, 3, 99173, 17, 5907, 20260703)
_CAPTURED = []


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


@torch.no_grad()
def record(null):
    gram = null.mT @ null
    error = gram.clone()
    error.diagonal(dim1=-2, dim2=-1).sub_(1.0)
    absolute = error.abs()
    rows = []
    row_l1 = absolute.sum(dim=2).amax(dim=1)
    max_abs = absolute.amax(dim=(1, 2))
    diag_abs = absolute.diagonal(dim1=-2, dim2=-1).amax(dim=1)
    frobenius = torch.linalg.vector_norm(error, dim=(1, 2))
    for index in range(null.shape[0]):
        rows.append({
            "index": index,
            "row_l1": float(row_l1[index]),
            "max_abs": float(max_abs[index]),
            "diag_abs": float(diag_abs[index]),
            "frobenius": float(frobenius[index]),
        })
    rows.sort(key=lambda row: row["row_l1"], reverse=True)
    _CAPTURED.append(rows)


def build_candidate():
    source = inspect.getsource(ORIGINAL).replace(
        "def nearrank1024_qr_candidate (",
        "def e1380_nearrank1024_qr_candidate (",
        1,
    )
    anchor = """    for _ in range (2 ):
        gram =null .mT @null 
"""
    if source.count(anchor) != 1:
        raise RuntimeError("null polar anchor changed")
    source = source.replace(anchor, "    _e1380_record (null )\n" + anchor, 1)
    namespace = dict(sub.__dict__)
    namespace["_e1380_record"] = record
    exec(compile(source, __file__, "exec"), namespace)
    return namespace["e1380_nearrank1024_qr_candidate"]


CANDIDATE = build_candidate()


@contextmanager
def patched():
    sub.nearrank1024_qr_candidate = CANDIDATE
    try:
        yield
    finally:
        sub.nearrank1024_qr_candidate = ORIGINAL


def matrix(rotation):
    declared = 770005 if rotation is None else _combine(770005, rotation)
    return generate_input(
        60, 1024, 0, benchmark_input_seed(declared), "nearrank"
    )


@torch.no_grad()
def main():
    if digest() != EXPECTED:
        raise RuntimeError(digest())
    result = {
        "experiment": "E1380 nearrank pre-polar null Gram diagnostic",
        "submission_sha256": EXPECTED,
        "cases": [],
    }
    for rotation in ROTATIONS:
        _CAPTURED.clear()
        data = matrix(rotation)
        with patched():
            output = sub.custom_kernel(data)
        checker = list(check_implementation(data, output))
        if len(_CAPTURED) != 1:
            raise RuntimeError(f"capture count {len(_CAPTURED)}")
        rows = _CAPTURED[0]
        row = {
            "rotation": rotation,
            "checker": checker,
            "max": {key: max(item[key] for item in rows) for key in ("row_l1", "max_abs", "diag_abs", "frobenius")},
            "worst_rows": rows[:8],
        }
        result["cases"].append(row)
        print(json.dumps(row, indent=2), flush=True)
        del output, data
    result["submission_sha256_at_finish"] = digest()
    result["submission_modified"] = False
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
