"""Paired dense1024 experiment: one root low-range CQR checkpoint.

The production route applies six low-projector iterations with a CQR after
iterations three and six.  This candidate keeps all six projector actions but
delays the first low CQR until iteration six.  The final high-complement CQR
and every child checkpoint are unchanged.
"""

from __future__ import annotations

from contextlib import contextmanager

import torch

import submission as sub


@torch.no_grad()
def candidate(
    data: torch.Tensor,
    *,
    low_precision_sign: bool = False,
    matrix_scale: torch.Tensor | None = None,
):
    previous_precision = torch.get_float32_matmul_precision()
    try:
        root_cqr_call = 0
        child_cqr_call = 0

        def root_orthogonalize(matrix: torch.Tensor, **kwargs):
            nonlocal root_cqr_call
            kwargs["gram_precision"] = (
                "highest" if root_cqr_call == 0 else "high"
            )
            root_cqr_call += 1
            return sub._e084_cholesky_orthonormalize512(matrix, **kwargs)

        def child_orthogonalize(matrix: torch.Tensor, **kwargs):
            nonlocal child_cqr_call
            kwargs["gram_precision"] = (
                "highest" if child_cqr_call == 0 else "high"
            )
            child_cqr_call += 1
            return sub._e084_cholesky_orthonormalize256(matrix, **kwargs)

        vectors, values = sub.dense512_manual_eigh(
            data,
            root_sign=6,
            root_range=6,
            root_reorth=6,
            child_sign=8,
            child_range=8,
            child_reorth=8,
            boundary=48,
            root_lanczos=3,
            child_lanczos=5,
            power_range=False,
            child_power_range=False,
            final_newton_steps=1,
            leaf_eigh_fn=sub._dense1024_leaf_eigh,
            root_orthogonalize_fn=root_orthogonalize,
            child_orthogonalize_fn=child_orthogonalize,
            root_lanczos_stats_fn=sub._e189_fused_n1024_lanczos3,
            child_lanczos_stats_fn=sub._e192_fused_n512_lanczos5,
            root_low_precision_sign=low_precision_sign,
            child_low_precision_sign=low_precision_sign,
            root_asymmetric_high_iterations=1,
            root_asymmetric_direct_complement=False,
            root_asymmetric_normalize_high=True,
            child_asymmetric_high_iterations=0,
            child_asymmetric_direct_complement=True,
            child_asymmetric_normalize_high=False,
        )
        return sub._certify_eigh_output(
            data,
            vectors,
            values,
            ((1, 4, -16, 17), (1, 2, -16, 17), (3, 4, -16, 17)),
            matrix_scale=matrix_scale,
        )
    finally:
        torch.set_float32_matmul_precision(previous_precision)


@torch.no_grad()
def skip_final_low_cqr(
    data: torch.Tensor,
    *,
    low_precision_sign: bool = False,
    matrix_scale: torch.Tensor | None = None,
):
    """Keep the iteration-3 checkpoint; normalize after iteration 6."""
    previous_precision = torch.get_float32_matmul_precision()
    try:
        root_call = 0
        child_call = 0

        def root_orthogonalize(matrix: torch.Tensor, **kwargs):
            nonlocal root_call
            call = root_call
            root_call += 1
            if call == 1:
                return sub.normalize_columns_(matrix)
            kwargs["gram_precision"] = "highest" if call == 0 else "high"
            return sub._e084_cholesky_orthonormalize512(matrix, **kwargs)

        def child_orthogonalize(matrix: torch.Tensor, **kwargs):
            nonlocal child_call
            kwargs["gram_precision"] = (
                "highest" if child_call == 0 else "high"
            )
            child_call += 1
            return sub._e084_cholesky_orthonormalize256(matrix, **kwargs)

        vectors, values = sub.dense512_manual_eigh(
            data,
            root_sign=6,
            root_range=6,
            root_reorth=3,
            child_sign=8,
            child_range=8,
            child_reorth=8,
            boundary=48,
            root_lanczos=3,
            child_lanczos=5,
            power_range=False,
            child_power_range=False,
            final_newton_steps=1,
            leaf_eigh_fn=sub._dense1024_leaf_eigh,
            root_orthogonalize_fn=root_orthogonalize,
            child_orthogonalize_fn=child_orthogonalize,
            root_lanczos_stats_fn=sub._e189_fused_n1024_lanczos3,
            child_lanczos_stats_fn=sub._e192_fused_n512_lanczos5,
            root_low_precision_sign=low_precision_sign,
            child_low_precision_sign=low_precision_sign,
            root_asymmetric_high_iterations=1,
            root_asymmetric_direct_complement=False,
            root_asymmetric_normalize_high=True,
            child_asymmetric_high_iterations=0,
            child_asymmetric_direct_complement=True,
            child_asymmetric_normalize_high=False,
        )
        return sub._certify_eigh_output(
            data,
            vectors,
            values,
            ((1, 4, -16, 17), (1, 2, -16, 17), (3, 4, -16, 17)),
            matrix_scale=matrix_scale,
        )
    finally:
        torch.set_float32_matmul_precision(previous_precision)


@contextmanager
def patched():
    original = sub._dense_1024_specialized
    sub._dense_1024_specialized = candidate
    try:
        yield
    finally:
        sub._dense_1024_specialized = original
