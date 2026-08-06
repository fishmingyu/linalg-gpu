"""E1435: close the eleven-row band child-completion robustness gap."""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
from pathlib import Path

import torch

import submission as sub
from reference import check_implementation
from research import e1393_exact31_dense_owned_refresh as screen
from research import e1395_exact31_deeper_sign as owned
from research import e1404_oracle_dense_seed_policy as policy
from research.e1397_exact31_oracle_median_center import exact_stats
from research.e1398_oracle_split_phase_diagnostic import split_stats
from research.e1407_owned_child_complete_qr import complete_owned
from research.e1411_rankdef_boundary_diagnostic import identity_boundary
from research.e1426_ieee_panel_complete_qr import ieee_panel_complete


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = screen.EXPECTED
OUTPUT = ROOT / "results/e1435_band11_child_complete_ablation.json"
ORIGINAL_SPLIT = sub.spectral_split_fast_cholesky
ORIGINAL_ROOT_CQR = sub._e1074_cholesky_orthonormalize512_pdl
ORIGINAL_CHILD_COMPLETE = sub._lapack_active256_complete
ORIGINAL_FAST_LEAF = sub._e507_dense1024_leaf_eigh_skip_newton
ORIGINAL_BOUNDARY = sub._e204_rankdef_n96_eigh


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


@torch.no_grad()
def ridge2_root_cqr(matrix, **kwargs):
    return ORIGINAL_ROOT_CQR(matrix, **{**kwargs, "ridge": 2.0e-6})


@contextmanager
def candidate_policy(child_complete, captures):
    policy.ROOT_RANDOM = True
    policy.CHILD_RANDOM = True

    def split_wrapper(matrix, *args, **kwargs):
        kwargs["lanczos_stats_fn"] = exact_stats
        kwargs["center_mode"] = "lanczos"
        previous = torch.get_float32_matmul_precision()
        torch.set_float32_matmul_precision("highest")
        try:
            basis, children = policy.POLICY_SPLIT(matrix, *args, **kwargs)
        finally:
            torch.set_float32_matmul_precision(previous)
        captures.append(split_stats(matrix, basis))
        return basis, children

    sub._e1074_cholesky_orthonormalize512_pdl = ridge2_root_cqr
    sub._lapack_active256_complete = child_complete
    sub.spectral_split_fast_cholesky = split_wrapper
    try:
        yield
    finally:
        sub.spectral_split_fast_cholesky = ORIGINAL_SPLIT
        sub._lapack_active256_complete = ORIGINAL_CHILD_COMPLETE
        sub._e1074_cholesky_orthonormalize512_pdl = ORIGINAL_ROOT_CQR


@torch.no_grad()
def main():
    if digest() != EXPECTED:
        raise RuntimeError(digest())
    exact, profiles, _ = screen.exact_input_and_profiles()
    indices = [i for i, value in enumerate(profiles) if value == "band"]
    data = exact.index_select(
        0, torch.tensor(indices, device=exact.device)
    ).contiguous()
    variants = (
        ("production", ORIGINAL_CHILD_COMPLETE),
        ("ieee_panel", ieee_panel_complete),
        ("simt2_random", lambda low: complete_owned(low, "simt2_random")),
        ("simt2_random_newton",
         lambda low: complete_owned(low, "simt2_random_newton")),
        ("system", lambda low: torch.linalg.qr(low, mode="complete")[0]),
    )
    sub._e507_dense1024_leaf_eigh_skip_newton = sub._dense1024_leaf_eigh
    sub._e204_rankdef_n96_eigh = identity_boundary
    rows = []
    try:
        for name, child_complete in variants:
            captures = []
            try:
                with candidate_policy(child_complete, captures):
                    output = owned.candidate(data, 20, 22, False)
                whole = list(check_implementation(data, output))
                per_row = [
                    list(check_implementation(
                        data[i:i + 1],
                        (output[0][i:i + 1], output[1][i:i + 1]),
                    ))
                    for i in range(data.shape[0])
                ]
                error = None
            except Exception as caught:
                torch.cuda.synchronize()
                whole = [False, "exception"]
                per_row = []
                error = repr(caught)
            row = {
                "name": name,
                "whole_checker": whole,
                "failed_rows": [
                    i for i, check in enumerate(per_row) if not check[0]
                ],
                "per_row": per_row,
                "splits": captures,
                "error": error,
            }
            rows.append(row)
            print(json.dumps({
                "name": name,
                "whole_checker": whole,
                "failed_rows": row["failed_rows"],
                "error": error,
            }, indent=2), flush=True)
    finally:
        sub._e204_rankdef_n96_eigh = ORIGINAL_BOUNDARY
        sub._e507_dense1024_leaf_eigh_skip_newton = ORIGINAL_FAST_LEAF
    result = {
        "experiment": "E1435 band11 child complete ablation",
        "submission_sha256": EXPECTED,
        "band_count": len(indices),
        "variants": rows,
        "submission_sha256_at_finish": digest(),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
