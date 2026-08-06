"""E1434: secret-like rowscale seed/batch/condition fuzz for ridge=2e-6."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import torch

import submission as sub
from reference import check_implementation, generate_input
from research import e1393_exact31_dense_owned_refresh as screen
from research import e1395_exact31_deeper_sign as owned
from research import e1426_ieee_panel_complete_qr as accurate
from research.e1411_rankdef_boundary_diagnostic import identity_boundary


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = screen.EXPECTED
OUTPUT = ROOT / "results/e1434_rowscale_ridge2_fuzz.json"
ORIGINAL_ROOT_CQR = sub._e1074_cholesky_orthonormalize512_pdl
ORIGINAL_FAST_LEAF = sub._e507_dense1024_leaf_eigh_skip_newton
ORIGINAL_BOUNDARY = sub._e204_rankdef_n96_eigh


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


@torch.no_grad()
def ridge2_root_cqr(matrix, **kwargs):
    return ORIGINAL_ROOT_CQR(matrix, **{**kwargs, "ridge": 2.0e-6})


@torch.no_grad()
def main():
    if digest() != EXPECTED:
        raise RuntimeError(digest())
    batches = (1, 2, 7, 16)
    conditions = (0, 2, 4, 6)
    base_seeds = (17, 5907, 99173, 20260703)
    sub._e1074_cholesky_orthonormalize512_pdl = ridge2_root_cqr
    sub._e507_dense1024_leaf_eigh_skip_newton = sub._dense1024_leaf_eigh
    sub._e204_rankdef_n96_eigh = identity_boundary
    rows = []
    try:
        for batch in batches:
            for cond, base_seed in zip(conditions, base_seeds):
                seed = base_seed + 1009 * batch + 97 * cond
                data = generate_input(batch, 1024, cond, seed, "rowscale")
                try:
                    with accurate.candidate_policy(False):
                        output = owned.candidate(data, 20, 22, False)
                    check = list(check_implementation(data, output))
                    finite = bool(
                        torch.isfinite(output[0]).all()
                        and torch.isfinite(output[1]).all()
                    )
                    error = None
                except Exception as caught:
                    torch.cuda.synchronize()
                    check = [False, "exception"]
                    finite = False
                    error = repr(caught)
                row = {
                    "batch": batch,
                    "cond": cond,
                    "seed": seed,
                    "checker": check,
                    "finite": finite,
                    "error": error,
                }
                rows.append(row)
                print(json.dumps(row, indent=2), flush=True)
    finally:
        sub._e204_rankdef_n96_eigh = ORIGINAL_BOUNDARY
        sub._e507_dense1024_leaf_eigh_skip_newton = ORIGINAL_FAST_LEAF
        sub._e1074_cholesky_orthonormalize512_pdl = ORIGINAL_ROOT_CQR
    result = {
        "experiment": "E1434 rowscale ridge2 secret-like fuzz",
        "submission_sha256": EXPECTED,
        "passed": sum(bool(row["checker"][0]) for row in rows),
        "total": len(rows),
        "cases": rows,
        "submission_sha256_at_finish": digest(),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
