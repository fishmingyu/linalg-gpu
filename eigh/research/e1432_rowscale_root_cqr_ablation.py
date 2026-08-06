"""E1432: identify the first nonfinite stage in batched n1024 root CQR."""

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
OUTPUT = ROOT / "results/e1432_rowscale_root_cqr_ablation.json"
ORIGINAL_SPLIT = sub.spectral_split_fast_cholesky
ORIGINAL_ROOT_CQR = sub._e1074_cholesky_orthonormalize512_pdl
ORIGINAL_CHILD_COMPLETE = sub._lapack_active256_complete
ORIGINAL_FAST_LEAF = sub._e507_dense1024_leaf_eigh_skip_newton
ORIGINAL_BOUNDARY = sub._e204_rankdef_n96_eigh


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def finite_rows(matrix):
    return [bool(x) for x in torch.isfinite(matrix).all(dim=(1, 2)).cpu()]


def magnitude_rows(matrix):
    return [float(x) for x in matrix.abs().amax(dim=(1, 2)).cpu()]


@torch.no_grad()
def serial_pdl_cqr(matrix, *, passes=2, ridge=1.0e-5,
                   final_ridge=1.0e-8, inverse_precision="highest",
                   gram_precision="highest"):
    del inverse_precision
    result = matrix
    for pass_index in range(passes):
        previous = torch.get_float32_matmul_precision()
        torch.set_float32_matmul_precision(gram_precision)
        gram = result.mT @ result
        torch.set_float32_matmul_precision(previous)
        scale = gram.diagonal(dim1=-2, dim2=-1).mean(dim=-1)
        pass_ridge = ridge if pass_index == 0 else min(ridge, final_ridge)
        l00 = sub._e084_potrf256_strided(
            gram, scale, leading_dimension=512, row_offset=0,
            column_offset=0, ridge=pass_ridge,
        )
        batch, rows, _ = result.shape
        l10 = torch.empty((batch, 256, 256), device=result.device)
        output = torch.empty((batch, rows, 512), device=result.device)
        sub._e1074_l10_pdl_kernel().launch(
            (batch, 8, 1), (256, 1, 1),
            (gram, l00, l10, batch, 512, 512, 256, 0, 256),
            shared_mem=sub._E084_SIMT_TRSM256_SHARED,
        )
        # Deliberately omit ProgrammaticStreamSerialization.  This is the
        # same math and kernels as E1074, but enforces ordinary queue order.
        sub._e084_cholesky_kernel(
            "right_trsm256_wmma_tf32x1_w4"
        ).launch(
            (batch, (rows + 31) // 32, 1), (128, 1, 1),
            (result, l00, output, batch, rows, 512, 0, 0, rows, 512, 0),
            shared_mem=sub._E084_TENSOR_TRSM256_SHARED,
        )
        y0 = output[:, :, :256]
        schur = torch.baddbmm(
            gram[:, 256:, 256:], l10, l10.mT, beta=1.0, alpha=-1.0
        )
        l11 = sub._e084_potrf256_strided(
            schur, scale, leading_dimension=256, row_offset=0,
            column_offset=0, ridge=pass_ridge,
        )
        residual = torch.baddbmm(
            result[:, :, 256:], y0, l10.mT, beta=1.0, alpha=-1.0
        )
        sub._e084_trsm256_tensor_strided(
            residual, l11, source_rows=rows, source_columns=256,
            row_offset=0, column_offset=0, rows=rows,
            destination=output, destination_column_offset=256,
        )
        result = output
    return result


@contextmanager
def candidate_policy(implementation, captures):
    policy.ROOT_RANDOM = False
    policy.CHILD_RANDOM = False

    def captured_cqr(matrix, **kwargs):
        entry = {
            "input_finite": finite_rows(matrix),
            "input_max_abs": magnitude_rows(matrix),
        }
        output = implementation(matrix, **kwargs)
        entry.update({
            "output_finite": finite_rows(output),
            "output_max_abs": magnitude_rows(output),
        })
        captures.append(entry)
        return output

    def split_wrapper(matrix, *args, **kwargs):
        kwargs["lanczos_stats_fn"] = exact_stats
        kwargs["center_mode"] = "lanczos"
        previous = torch.get_float32_matmul_precision()
        torch.set_float32_matmul_precision("highest")
        try:
            basis, children = policy.POLICY_SPLIT(matrix, *args, **kwargs)
        finally:
            torch.set_float32_matmul_precision(previous)
        if matrix.shape[-1] == 1024:
            captures.append({"root_split": split_stats(matrix, basis)})
        return basis, children

    sub._e1074_cholesky_orthonormalize512_pdl = captured_cqr
    sub._lapack_active256_complete = (
        lambda matrix: torch.linalg.qr(matrix, mode="complete")[0]
    )
    sub.spectral_split_fast_cholesky = split_wrapper
    try:
        yield
    finally:
        sub.spectral_split_fast_cholesky = ORIGINAL_SPLIT
        sub._e1074_cholesky_orthonormalize512_pdl = ORIGINAL_ROOT_CQR
        sub._lapack_active256_complete = ORIGINAL_CHILD_COMPLETE


@torch.no_grad()
def main():
    if digest() != EXPECTED:
        raise RuntimeError(digest())
    exact, profiles, _ = screen.exact_input_and_profiles()
    indices = [i for i, value in enumerate(profiles) if value == "rowscale"]
    data = exact.index_select(
        0, torch.tensor(indices, device=exact.device)
    ).contiguous()
    variants = (
        ("pdl", ORIGINAL_ROOT_CQR),
        ("pdl_ridge_2e-6", lambda matrix, **kwargs:
         ORIGINAL_ROOT_CQR(matrix, **{**kwargs, "ridge": 2.0e-6})),
        ("pdl_ridge_3e-6", lambda matrix, **kwargs:
         ORIGINAL_ROOT_CQR(matrix, **{**kwargs, "ridge": 3.0e-6})),
        ("pdl_ridge_5e-6", lambda matrix, **kwargs:
         ORIGINAL_ROOT_CQR(matrix, **{**kwargs, "ridge": 5.0e-6})),
        ("pdl_ridge_7e-6", lambda matrix, **kwargs:
         ORIGINAL_ROOT_CQR(matrix, **{**kwargs, "ridge": 7.0e-6})),
        ("pdl_ridge_1e-5", lambda matrix, **kwargs:
         ORIGINAL_ROOT_CQR(matrix, **{**kwargs, "ridge": 1.0e-5})),
        ("pdl_ridge_1e-4", lambda matrix, **kwargs:
         ORIGINAL_ROOT_CQR(matrix, **{**kwargs, "ridge": 1.0e-4})),
        ("pdl_ridge_1e-3", lambda matrix, **kwargs:
         ORIGINAL_ROOT_CQR(matrix, **{**kwargs, "ridge": 1.0e-3})),
        ("serial_same_kernels", serial_pdl_cqr),
        ("non_pdl_factor_solve", sub._e084_cholesky_orthonormalize512),
        ("system_reduced_qr", lambda matrix, **kwargs:
         torch.linalg.qr(matrix, mode="reduced")[0]),
    )
    sub._e507_dense1024_leaf_eigh_skip_newton = sub._dense1024_leaf_eigh
    sub._e204_rankdef_n96_eigh = identity_boundary
    rows = []
    try:
        for name, implementation in variants:
            captures = []
            try:
                with candidate_policy(implementation, captures):
                    output = owned.candidate(data, 20, 22, False)
                checker = list(check_implementation(data, output))
                error = None
            except Exception as caught:
                torch.cuda.synchronize()
                checker = [False, "exception"]
                error = repr(caught)
            row = {
                "name": name,
                "checker": checker,
                "captures": captures,
                "error": error,
            }
            rows.append(row)
            print(json.dumps(row, indent=2), flush=True)
    finally:
        sub._e204_rankdef_n96_eigh = ORIGINAL_BOUNDARY
        sub._e507_dense1024_leaf_eigh_skip_newton = ORIGINAL_FAST_LEAF
    result = {
        "experiment": "E1432 rowscale root CQR ablation",
        "submission_sha256": EXPECTED,
        "rowscale_count": len(indices),
        "variants": rows,
        "submission_sha256_at_finish": digest(),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
