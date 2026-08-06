"""E1384: diagnose the rare n160 TF32 replay failure for guarded fallback."""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
from pathlib import Path

import torch

import submission as sub
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research import e1273_selective_leaf_replay_tf32 as selective


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "60029b20fd297b98d128eb3807a8ed47a74532200d25f10da413a10a9c925cbc"
OUTPUT = ROOT / "results/e1384_dense512_tf32_leaf_risk_diagnostic.json"
ORIGINAL = sub._tensor_wy_backtransform_saved_
_ROWS = []


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


@torch.no_grad()
def stats(vectors):
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    gram = vectors.mT @ vectors
    torch.set_float32_matmul_precision(previous)
    error = gram.clone()
    error.diagonal(dim1=-2, dim2=-1).sub_(1.0)
    absolute = error.abs()
    row_l1 = absolute.sum(dim=2).amax(dim=1)
    max_abs = absolute.amax(dim=(1, 2))
    diag_abs = absolute.diagonal(dim1=-2, dim2=-1).amax(dim=1)
    rows = [
        {
            "index": index,
            "row_l1": float(row_l1[index]),
            "max_abs": float(max_abs[index]),
            "diag_abs": float(diag_abs[index]),
        }
        for index in range(vectors.shape[0])
    ]
    rows.sort(key=lambda row: row["row_l1"], reverse=True)
    return rows


@torch.no_grad()
def wrapper(vectors, saved, *, factor_warps=4, block_cols=64, use_tf32=None):
    if vectors.shape[-1] != 160:
        return ORIGINAL(
            vectors,
            saved,
            factor_warps=factor_warps,
            block_cols=block_cols,
            use_tf32=use_tf32,
        )
    selective.TARGET = 160
    selective.MASK = (1 << 5) - 1
    try:
        output = selective.replay(
            vectors,
            saved,
            factor_warps=factor_warps,
            block_cols=block_cols,
        )
    finally:
        selective.TARGET = 0
        selective.MASK = 0
    _ROWS.append(stats(output))
    return output


@contextmanager
def patched():
    sub._tensor_wy_backtransform_saved_ = wrapper
    try:
        yield
    finally:
        sub._tensor_wy_backtransform_saved_ = ORIGINAL


def matrix(rotation=None):
    declared = 1029 if rotation is None else _combine(1029, rotation)
    return generate_input(
        640, 512, 2, benchmark_input_seed(declared), "dense"
    )


@torch.no_grad()
def main():
    if digest() != EXPECTED:
        raise RuntimeError(digest())
    result = {
        "experiment": "E1384 dense512 n160 TF32 leaf risk diagnostic",
        "submission_sha256": EXPECTED,
        "cases": [],
    }
    for rotation in (None, 5):
        _ROWS.clear()
        data = matrix(rotation)
        with patched():
            output = sub.custom_kernel(data)
        checker = list(check_implementation(data, output))
        captures = _ROWS.copy()
        row = {
            "rotation": rotation,
            "checker": checker,
            "capture_count": len(captures),
            "captures": [
                {
                    "leaf_count": len(rows),
                    "max": {
                        key: max(item[key] for item in rows)
                        for key in ("row_l1", "max_abs", "diag_abs")
                    },
                    "worst_rows": rows[:16],
                }
                for rows in captures
            ],
        }
        result["cases"].append(row)
        print(json.dumps(row, indent=2), flush=True)
        del output, data
    result["submission_sha256_at_finish"] = digest()
    result["submission_modified"] = False
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
