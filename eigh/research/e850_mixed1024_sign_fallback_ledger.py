"""E850 sign-GEMM deletion bound and exact-fallback ledger."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from research import e850_mixed1024_context_profile as base
from reference import check_implementation


sub = base.sub
OUTPUT = ROOT / "results/e850_mixed1024_sign_fallback_ledger.json"
ORIGINAL_BMM = torch.bmm
ORIGINAL_BADDBMM = torch.baddbmm
ORIGINAL_EIGH = torch.linalg.eigh


@torch.no_grad()
def main():
    start = base.environment("e850_sign_start")
    data = base.matrix_for()
    masks = base.route_masks(data)
    dense = data[masks["dense"]].contiguous()
    sub._dense_1024_specialized(dense, low_precision_sign=True)
    torch.cuda.synchronize()
    records = []

    def timed_call(name, function, args, kwargs):
        begin = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        begin.record()
        output = function(*args, **kwargs)
        end.record()
        shape = list(args[-2].shape) if len(args) >= 2 else None
        records.append((name, shape, begin, end))
        return output

    def bmm(*args, **kwargs):
        return timed_call("bmm", ORIGINAL_BMM, args, kwargs)

    def baddbmm(*args, **kwargs):
        return timed_call("baddbmm", ORIGINAL_BADDBMM, args, kwargs)

    torch.bmm = bmm
    torch.baddbmm = baddbmm
    try:
        dense_output = sub._dense_1024_specialized(
            dense, low_precision_sign=True
        )
        torch.cuda.synchronize()
    finally:
        torch.bmm = ORIGINAL_BMM
        torch.baddbmm = ORIGINAL_BADDBMM
    dense_check = list(check_implementation(dense, dense_output))
    calls = [
        {
            "name": name,
            "shape": shape,
            "milliseconds": float(begin.elapsed_time(end)),
        }
        for name, shape, begin, end in records
    ]
    sign = {}
    for batch, n in ((17, 1024), (34, 512)):
        selected = [
            row
            for row in calls
            if row["shape"] == [batch, n, n]
            and row["name"] in ("bmm", "baddbmm")
        ]
        sign[f"batch{batch}_n{n}"] = {
            "call_count": len(selected),
            "total_ms": sum(row["milliseconds"] for row in selected),
            "calls": selected,
        }

    eigh_shapes = []

    def eigh(matrix, *args, **kwargs):
        eigh_shapes.append(list(matrix.shape))
        return ORIGINAL_EIGH(matrix, *args, **kwargs)

    torch.linalg.eigh = eigh
    try:
        parent_output = sub.custom_kernel(data)
        torch.cuda.synchronize()
    finally:
        torch.linalg.eigh = ORIGINAL_EIGH
    fallback_rows = sum(
        shape[0] for shape in eigh_shapes if shape[-2:] == [1024, 1024]
    )
    result = {
        "experiment": "E850 mixed1024 sign and fallback ledger",
        "environment_start": start,
        "dense_checker": dense_check,
        "sign_gemm": sign,
        "all_root_plus_child_sign_perfect_deletion_upper_ms": sum(
            row["total_ms"] for row in sign.values()
        ),
        "parent_checker": list(check_implementation(data, parent_output)),
        "torch_linalg_eigh_shapes": eigh_shapes,
        "exact_n1024_fallback_rows": fallback_rows,
        "environment_finish": base.environment("e850_sign_finish"),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
