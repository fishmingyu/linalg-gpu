"""Accuracy attribution for the block-176 geometric rank checkpoint."""

from __future__ import annotations

from contextlib import contextmanager
import statistics

import torch

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
import research.e464_cqr352_block176 as e464
from research.e463_geometric352_combined import make_candidate
from utils import clear_l2_cache


@torch.no_grad()
def block_scalar(matrix: torch.Tensor, **kwargs):
    original = sub._e202_n352_potrf176_kernel
    sub._e202_n352_potrf176_kernel = lambda: sub._n176_choleskyqr_kernel(
        "potrf176_block16_ridge"
    )
    try:
        return e464.cqr352_block176(matrix, **kwargs)
    finally:
        sub._e202_n352_potrf176_kernel = original


@torch.no_grad()
def block_normalized(matrix: torch.Tensor, **kwargs):
    result = e464.cqr352_block176(matrix, **kwargs)
    return sub.normalize_columns_(result, use_pdl=False)


@torch.no_grad()
def block_scalar_normalized(matrix: torch.Tensor, **kwargs):
    result = block_scalar(matrix, **kwargs)
    return sub.normalize_columns_(result, use_pdl=False)


@torch.no_grad()
def block_newton(matrix: torch.Tensor, **kwargs):
    result = e464.cqr352_block176(matrix, **kwargs)
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    gram = result.mT @ result
    result = torch.baddbmm(result, result, gram, beta=1.5, alpha=-0.5)
    torch.set_float32_matmul_precision(previous)
    return result


ORIGINAL_CQR = sub.cholesky_orthonormalize
ORIGINAL_LEAF = sub._e209_geometric_magnitude_split_n352


@contextmanager
def patched(cqr, leaf):
    sub.cholesky_orthonormalize = cqr
    sub._e209_geometric_magnitude_split_n352 = leaf
    try:
        yield
    finally:
        sub.cholesky_orthonormalize = ORIGINAL_CQR
        sub._e209_geometric_magnitude_split_n352 = ORIGINAL_LEAF


def parent(data, cqr, leaf):
    with patched(cqr, leaf):
        return sub.custom_kernel(data)


@torch.no_grad()
def main():
    data = generate_input(
        60, 1024, 0, benchmark_input_seed(780007),
        "lapack_dense_geometric_spectrum",
    )
    leaf = make_candidate(23, True)
    variants = [
        ("production", ORIGINAL_CQR, ORIGINAL_LEAF),
        ("wmma", e464.cqr352_block176, leaf),
        ("scalar", block_scalar, leaf),
        ("normalized", block_normalized, leaf),
        ("scalar_normalized", block_scalar_normalized, leaf),
        ("newton", block_newton, leaf),
    ]
    for _, cqr, leaf_fn in variants:
        parent(data, cqr, leaf_fn)
    torch.cuda.synchronize()
    samples = {name: [] for name, _, _ in variants}
    for pair in range(14):
        order = variants if pair % 2 == 0 else reversed(variants)
        for name, cqr, leaf_fn in order:
            clear_l2_cache()
            begin = torch.cuda.Event(True)
            end = torch.cuda.Event(True)
            begin.record()
            output = parent(data, cqr, leaf_fn)
            end.record()
            end.synchronize()
            samples[name].append(begin.elapsed_time(end))
            del output
    for name, cqr, leaf_fn in variants:
        output = parent(data, cqr, leaf_fn)
        print(
            f"{name} median={statistics.median(samples[name]):.6f} "
            f"samples={samples[name]} check={check_implementation(data, output)}",
            flush=True,
        )


if __name__ == "__main__":
    main()
