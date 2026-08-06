"""BW456: accurate direct FP32-SIMT n256 RHS solve for nearrank1024.

This is the precision-preserving sibling of BW455.  It replaces generic
block-inverse construction only for rank-256 RHS applications, using the
production FP32 FMA panel TRSM rather than its TF32 WMMA sibling.
"""

from __future__ import annotations

import contextlib
import json
from pathlib import Path
from typing import Iterator

import torch

import submission as sub
from research import bw455_nearrank_direct_trsm256 as harness


ROOT = Path(__file__).resolve().parents[1]
ORIGINAL_SOLVE = sub.block_inverse_triangular_solve


@torch.no_grad()
def direct_simt_rank256(
    matrix: torch.Tensor, lower: torch.Tensor, *, precision: str = "highest"
) -> torch.Tensor:
    if matrix.shape[-1] != 256:
        return ORIGINAL_SOLVE(matrix, lower, precision=precision)
    rows = matrix.shape[1]
    return sub._e084_trsm256_simt_strided(
        matrix,
        lower,
        source_rows=rows,
        source_columns=256,
        row_offset=0,
        column_offset=0,
        rows=rows,
    )


@contextlib.contextmanager
def patched() -> Iterator[None]:
    original = sub.block_inverse_triangular_solve
    sub.block_inverse_triangular_solve = direct_simt_rank256
    try:
        yield
    finally:
        sub.block_inverse_triangular_solve = original


# Reuse the fully paired/rotated harness while swapping its patch context.
harness.patched = patched


def main() -> None:
    result = harness.evaluate(15)
    result["candidate"] = "direct_fp32_simt_rank256_rhs_trsm"
    result["decision"] = (
        "promote for integration audit"
        if result["checker"]["passed"]
        and all(row["checker"]["passed"] for row in result["rotations"])
        and result["timing"]["speedup"] >= 1.005
        else "close: checker or half-percent parent gate failed"
    )
    output = ROOT / "results" / "bw456_nearrank_direct_simt_trsm256.json"
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"decision": result["decision"], "timing": result["timing"]}, indent=2))
    print(f"wrote {output}", flush=True)


if __name__ == "__main__":
    main()
