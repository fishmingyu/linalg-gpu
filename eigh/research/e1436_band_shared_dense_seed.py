"""E1436: remove per-row Gaussian tail failures with shared dense seeds."""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
import math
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
OUTPUT = ROOT / "results/e1436_band_shared_dense_seed.json"
ORIGINAL_SPLIT = sub.spectral_split_fast_cholesky
ORIGINAL_ROOT_CQR = sub._e1074_cholesky_orthonormalize512_pdl
ORIGINAL_CHILD_COMPLETE = sub._lapack_active256_complete
ORIGINAL_FAST_LEAF = sub._e507_dense1024_leaf_eigh_skip_newton
ORIGINAL_BOUNDARY = sub._e204_rankdef_n96_eigh
POLICY_GLOBALS = policy.POLICY_SPLIT.__wrapped__.__globals__
ORIGINAL_POLICY_SEED = POLICY_GLOBALS["policy_seed"]


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


@torch.no_grad()
def ridge2_root_cqr(matrix, **kwargs):
    return ORIGINAL_ROOT_CQR(matrix, **{**kwargs, "ridge": 2.0e-6})


@contextmanager
def candidate_policy(seed_offset, captures):
    policy.ROOT_RANDOM = True
    policy.CHILD_RANDOM = True
    shared = {}

    @torch.no_grad()
    def shared_seed(matrix, rank):
        if matrix.shape[-1] != 1024:
            return ORIGINAL_POLICY_SEED(matrix, rank)
        key = (matrix.device.index, matrix.shape[-1], rank)
        base = shared.get(key)
        if base is None:
            generator = torch.Generator(device=matrix.device)
            generator.manual_seed(20260706 + 1024 + seed_offset)
            base = torch.randn(
                (1, 1024, rank), device=matrix.device, dtype=matrix.dtype,
                generator=generator,
            ) / math.sqrt(1024.0)
            shared[key] = base
        return base.expand(matrix.shape[0], -1, -1).clone()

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

    POLICY_GLOBALS["policy_seed"] = shared_seed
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
        POLICY_GLOBALS["policy_seed"] = ORIGINAL_POLICY_SEED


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
        for seed_offset in (0, 1, 17, 5907, 99173):
            captures = []
            try:
                with candidate_policy(seed_offset, captures):
                    output = owned.candidate(data, 20, 22, False)
                checker = list(check_implementation(data, output))
                failed_rows = []
                for index in range(data.shape[0]):
                    local = check_implementation(
                        data[index:index + 1],
                        (output[0][index:index + 1],
                         output[1][index:index + 1]),
                    )
                    if not local[0]:
                        failed_rows.append(index)
                error = None
            except Exception as caught:
                torch.cuda.synchronize()
                checker = [False, "exception"]
                failed_rows = []
                error = repr(caught)
            row = {
                "seed_offset": seed_offset,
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
        "experiment": "E1436 band shared dense root seeds",
        "submission_sha256": EXPECTED,
        "band_count": len(indices),
        "variants": rows,
        "submission_sha256_at_finish": digest(),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
