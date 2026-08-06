"""E1407: owned accurate 512x256 complete-QR constructions for band."""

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


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = screen.EXPECTED
OUTPUT = ROOT / "results/e1407_owned_child_complete_qr.json"
ORIGINAL_SPLIT = sub.spectral_split_fast_cholesky
ORIGINAL_CHILD_COMPLETE = sub._lapack_active256_complete
CAPTURES = []


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def cqr(matrix, passes, ridge=1.0e-6):
    return sub._e084_cholesky_orthonormalize256(
        matrix, passes=passes, ridge=ridge, final_ridge=1.0e-8,
        inverse_precision="highest", gram_precision="highest",
    )


def cqr_simt(matrix, passes, ridge=1.0e-6):
    result = matrix
    for pass_index in range(passes):
        previous = torch.get_float32_matmul_precision()
        torch.set_float32_matmul_precision("highest")
        gram = result.mT @ result
        torch.set_float32_matmul_precision(previous)
        scale = gram.diagonal(dim1=-2, dim2=-1).mean(dim=-1)
        pass_ridge = ridge if pass_index == 0 else min(ridge, 1.0e-8)
        lower = sub._e084_potrf256_strided(
            gram, scale, leading_dimension=256, row_offset=0,
            column_offset=0, ridge=pass_ridge,
        )
        result = sub._e084_trsm256_simt_strided(
            result, lower, source_rows=result.shape[1],
            source_columns=256, row_offset=0, column_offset=0,
            rows=result.shape[1],
        )
    return result


@torch.no_grad()
def random_seed(matrix, offset):
    generator = torch.Generator(device=matrix.device)
    generator.manual_seed(20260706 + offset)
    return torch.randn(
        matrix.shape, device=matrix.device, dtype=matrix.dtype,
        generator=generator,
    ) / math.sqrt(float(matrix.shape[-2]))


@torch.no_grad()
def complete_owned(matrix, mode):
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    if mode in ("thin_random", "thin_random_newton"):
        low = sub._e1233_lapack_active256_thin(matrix.contiguous())
        low = cqr_simt(low, 1, ridge=1.0e-7)
        high = random_seed(matrix, 512)
        high -= low @ (low.mT @ high)
        high = sub._e1233_lapack_active256_thin(high.contiguous())
        high -= low @ (low.mT @ high)
        high = cqr_simt(high, 1, ridge=1.0e-7)
    elif mode == "thin_householder":
        low = sub._e1233_lapack_active256_thin(matrix.contiguous())
        high = sub._rankdef_householder_complement(low)
    else:
        low_passes = 1 if mode == "cqr1_householder" else 2
        low = (cqr_simt(matrix, low_passes) if mode.startswith("simt")
               else cqr(matrix, low_passes))
        if mode in ("cqr1_householder", "cqr2_householder"):
            high = sub._rankdef_householder_complement(low)
        else:
            high = random_seed(matrix, 512)
            high -= low @ (low.mT @ high)
            high = (cqr_simt(high, 2) if mode.startswith("simt")
                    else cqr(high, 2))
            high -= low @ (low.mT @ high)
            high = (cqr_simt(high, 1, ridge=1.0e-7)
                    if mode.startswith("simt")
                    else cqr(high, 1, ridge=1.0e-7))
    basis = torch.cat((low, high), dim=-1)
    if mode.endswith("newton"):
        eye = torch.eye(512, device=matrix.device).expand(
            matrix.shape[0], -1, -1
        )
        basis = 0.5 * basis @ (3.0 * eye - basis.mT @ basis)
    torch.set_float32_matmul_precision(previous)
    return basis


@contextmanager
def candidate_policy(mode):
    policy.ROOT_RANDOM = True
    policy.CHILD_RANDOM = True

    def child_complete(low):
        if mode == "production":
            return ORIGINAL_CHILD_COMPLETE(low)
        return complete_owned(low, mode)

    def wrapper(matrix, *args, **kwargs):
        kwargs["lanczos_stats_fn"] = exact_stats
        kwargs["center_mode"] = "lanczos"
        previous = torch.get_float32_matmul_precision()
        torch.set_float32_matmul_precision("highest")
        try:
            basis, children = policy.POLICY_SPLIT(matrix, *args, **kwargs)
        finally:
            torch.set_float32_matmul_precision(previous)
        CAPTURES.append(split_stats(matrix, basis))
        return basis, children

    sub._lapack_active256_complete = child_complete
    sub.spectral_split_fast_cholesky = wrapper
    try:
        yield
    finally:
        sub.spectral_split_fast_cholesky = ORIGINAL_SPLIT
        sub._lapack_active256_complete = ORIGINAL_CHILD_COMPLETE


@torch.no_grad()
def main():
    if digest() != EXPECTED:
        raise RuntimeError(digest())
    exact, profiles, _ = screen.exact_input_and_profiles()
    data = exact[profiles.index("band"):profiles.index("band") + 1]
    rows = []
    for mode in (
        "production", "thin_householder", "cqr1_householder",
        "cqr2_householder", "cqr2_random", "cqr2_random_newton",
        "simt2_random", "simt2_random_newton",
        "thin_random", "thin_random_newton",
    ):
        CAPTURES.clear()
        try:
            with candidate_policy(mode):
                output = owned.candidate(data, 20, 22, False)
            row = {
                "mode": mode,
                "checker": list(check_implementation(data, output)),
                "splits": CAPTURES.copy(),
                "finite": bool(torch.isfinite(output[0]).all() and
                               torch.isfinite(output[1]).all()),
                "error": None,
            }
        except Exception as error:
            torch.cuda.synchronize()
            row = {
                "mode": mode,
                "checker": [False, "exception"],
                "splits": CAPTURES.copy(),
                "finite": False,
                "error": repr(error),
            }
        rows.append(row)
        print(json.dumps(row, indent=2), flush=True)
    OUTPUT.write_text(json.dumps({
        "experiment": "E1407 owned child complete QR",
        "submission_sha256": EXPECTED,
        "variants": rows,
        "submission_sha256_at_finish": digest(),
        "submission_modified": False,
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
