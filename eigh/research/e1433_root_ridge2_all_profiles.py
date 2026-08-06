"""E1433: validate the root CQR ridge=2e-6 repair across exact profiles."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import torch

import submission as sub
from reference import check_implementation
from research import e1393_exact31_dense_owned_refresh as screen
from research import e1395_exact31_deeper_sign as owned
from research import e1426_ieee_panel_complete_qr as accurate
from research.e1411_rankdef_boundary_diagnostic import identity_boundary


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = screen.EXPECTED
OUTPUT = ROOT / "results/e1433_root_ridge2_all_profiles.json"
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
    exact, profiles, _ = screen.exact_input_and_profiles()
    sub._e1074_cholesky_orthonormalize512_pdl = ridge2_root_cqr
    sub._e507_dense1024_leaf_eigh_skip_newton = sub._dense1024_leaf_eigh
    sub._e204_rankdef_n96_eigh = identity_boundary
    rows = []
    try:
        for profile in ("rowscale", "band", "psd", "rankdef", "nearrank",
                        "spectrum"):
            indices = [
                i for i, value in enumerate(profiles) if value == profile
            ]
            data = exact.index_select(
                0, torch.tensor(indices, device=exact.device)
            ).contiguous()
            try:
                with accurate.candidate_policy(profile == "band"):
                    output = owned.candidate(data, 20, 22, False)
                row = {
                    "profile": profile,
                    "count": len(indices),
                    "checker": list(check_implementation(data, output)),
                    "finite": bool(
                        torch.isfinite(output[0]).all()
                        and torch.isfinite(output[1]).all()
                    ),
                    "error": None,
                }
            except Exception as caught:
                torch.cuda.synchronize()
                row = {
                    "profile": profile,
                    "count": len(indices),
                    "checker": [False, "exception"],
                    "finite": False,
                    "error": repr(caught),
                }
            rows.append(row)
            print(json.dumps(row, indent=2), flush=True)
    finally:
        sub._e204_rankdef_n96_eigh = ORIGINAL_BOUNDARY
        sub._e507_dense1024_leaf_eigh_skip_newton = ORIGINAL_FAST_LEAF
        sub._e1074_cholesky_orthonormalize512_pdl = ORIGINAL_ROOT_CQR
    result = {
        "experiment": "E1433 root CQR ridge2 all exact profiles",
        "submission_sha256": EXPECTED,
        "profiles": rows,
        "submission_sha256_at_finish": digest(),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
