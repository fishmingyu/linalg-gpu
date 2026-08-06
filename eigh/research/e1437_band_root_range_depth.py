"""E1437: find the minimum root range depth that closes band row four."""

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
from research.e1411_rankdef_boundary_diagnostic import identity_boundary


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = screen.EXPECTED
OUTPUT = ROOT / "results/e1437_band_root_range_depth.json"
ORIGINAL_SPLIT = sub.spectral_split_fast_cholesky
ORIGINAL_DENSE = sub.dense512_manual_eigh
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
def candidate_policy(root_range, captures):
    policy.ROOT_RANDOM = True
    policy.CHILD_RANDOM = True

    def dense_wrapper(data, **kwargs):
        kwargs["root_range"] = root_range
        return ORIGINAL_DENSE(data, **kwargs)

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

    sub.dense512_manual_eigh = dense_wrapper
    sub._e1074_cholesky_orthonormalize512_pdl = ridge2_root_cqr
    sub._lapack_active256_complete = (
        lambda low: torch.linalg.qr(low, mode="complete")[0]
    )
    sub.spectral_split_fast_cholesky = split_wrapper
    try:
        yield
    finally:
        sub.spectral_split_fast_cholesky = ORIGINAL_SPLIT
        sub._lapack_active256_complete = ORIGINAL_CHILD_COMPLETE
        sub._e1074_cholesky_orthonormalize512_pdl = ORIGINAL_ROOT_CQR
        sub.dense512_manual_eigh = ORIGINAL_DENSE


@torch.no_grad()
def main():
    if digest() != EXPECTED:
        raise RuntimeError(digest())
    exact, profiles, _ = screen.exact_input_and_profiles()
    indices = [i for i, value in enumerate(profiles) if value == "band"]
    data = exact.index_select(
        0, torch.tensor(indices, device=exact.device)
    ).contiguous()
    sub._e507_dense1024_leaf_eigh_skip_newton = sub._dense1024_leaf_eigh
    sub._e204_rankdef_n96_eigh = identity_boundary
    rows = []
    try:
        for root_range in (6, 7, 8, 9, 10, 12):
            captures = []
            try:
                with candidate_policy(root_range, captures):
                    output = owned.candidate(data, 20, 22, False)
                checker = list(check_implementation(data, output))
                failed_rows = []
                for index in range(data.shape[0]):
                    if not check_implementation(
                        data[index:index + 1],
                        (output[0][index:index + 1],
                         output[1][index:index + 1]),
                    )[0]:
                        failed_rows.append(index)
                error = None
            except Exception as caught:
                torch.cuda.synchronize()
                checker = [False, "exception"]
                failed_rows = []
                error = repr(caught)
            row = {
                "root_range": root_range,
                "checker": checker,
                "failed_rows": failed_rows,
                "root_cross": (
                    captures[0]["cross_row_l1_relative"] if captures else []
                ),
                "error": error,
            }
            rows.append(row)
            print(json.dumps(row, indent=2), flush=True)
    finally:
        sub._e204_rankdef_n96_eigh = ORIGINAL_BOUNDARY
        sub._e507_dense1024_leaf_eigh_skip_newton = ORIGINAL_FAST_LEAF
    result = {
        "experiment": "E1437 band root range depth",
        "submission_sha256": EXPECTED,
        "band_count": len(indices),
        "variants": rows,
        "submission_sha256_at_finish": digest(),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
