"""Attribute geometric CQR352 sensitivity to block factor vs owned solve."""

from __future__ import annotations

from contextlib import contextmanager
import statistics

import torch

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.e463_geometric352_combined import make_candidate
from utils import clear_l2_cache


ORIGINAL_CQR = sub.cholesky_orthonormalize
ORIGINAL_LEAF = sub._e209_geometric_magnitude_split_n352


def regularized_gram(matrix, ridge, precision):
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision(precision)
    gram = matrix.mT @ matrix
    torch.set_float32_matmul_precision(previous)
    diagonal = gram.diagonal(dim1=-2, dim2=-1)
    diagonal.add_(float(ridge) * diagonal.mean(dim=-1)[:, None])
    return gram


def owned_solve(matrix, lower):
    batch, rows, _ = matrix.shape
    source0 = matrix[:, :, :176].contiguous()
    result0 = torch.empty_like(source0)
    trsm = sub._n176_choleskyqr_kernel("right_trsm176_block16_rows16")
    trsm.launch(
        (batch, (rows + 15) // 16, 1), (256, 1, 1),
        (source0, lower[:, :176, :176].contiguous(), result0, batch, rows),
        shared_mem=176 * 16 * 4,
    )
    residual1 = torch.baddbmm(
        matrix[:, :, 176:].contiguous(), result0,
        lower[:, 176:, :176].contiguous().mT,
        beta=1.0, alpha=-1.0,
    )
    result1 = torch.empty_like(residual1)
    trsm.launch(
        (batch, (rows + 15) // 16, 1), (256, 1, 1),
        (residual1, lower[:, 176:, 176:].contiguous(), result1, batch, rows),
        shared_mem=176 * 16 * 4,
    )
    return torch.cat((result0, result1), dim=-1)


def block_torch_factor(gram):
    lower00 = torch.linalg.cholesky(gram[:, :176, :176].contiguous())
    lower10 = torch.linalg.solve_triangular(
        lower00, gram[:, 176:, :176].contiguous().mT, upper=False
    ).mT.contiguous()
    schur = torch.baddbmm(
        gram[:, 176:, 176:].contiguous(), lower10, lower10.mT,
        beta=1.0, alpha=-1.0,
    )
    lower11 = torch.linalg.cholesky(schur)
    lower = torch.zeros_like(gram)
    lower[:, :176, :176] = lower00
    lower[:, 176:, :176] = lower10
    lower[:, 176:, 176:] = lower11
    return lower


def owned_block_factor(gram):
    batch = gram.shape[0]
    kernel = sub._e202_n352_potrf176_kernel()
    trsm = sub._n176_choleskyqr_kernel("right_trsm176_block16_rows16")
    lower00 = torch.empty((batch, 176, 176), device=gram.device)
    kernel.launch(
        (batch, 1, 1), (640, 1, 1),
        (gram[:, :176, :176].contiguous(), lower00, batch, 0.0),
        shared_mem=(176 * 176 + 1) * 4,
    )
    source10 = gram[:, 176:, :176].contiguous()
    lower10 = torch.empty_like(source10)
    trsm.launch(
        (batch, 11, 1), (256, 1, 1),
        (source10, lower00, lower10, batch, 176),
        shared_mem=176 * 16 * 4,
    )
    schur = torch.baddbmm(
        gram[:, 176:, 176:].contiguous(), lower10, lower10.mT,
        beta=1.0, alpha=-1.0,
    )
    lower11 = torch.empty_like(schur)
    kernel.launch(
        (batch, 1, 1), (640, 1, 1),
        (schur, lower11, batch, 0.0),
        shared_mem=(176 * 176 + 1) * 4,
    )
    lower = torch.zeros_like(gram)
    lower[:, :176, :176] = lower00
    lower[:, 176:, :176] = lower10
    lower[:, 176:, 176:] = lower11
    return lower


def make_cqr(factor_kind, solve_kind):
    @torch.no_grad()
    def function(
        matrix, *, passes=2, ridge=1e-5, final_ridge=1e-8,
        inverse_precision="highest", gram_precision="highest",
    ):
        if matrix.shape[-1] != 352 or passes != 1:
            return ORIGINAL_CQR(
                matrix, passes=passes, ridge=ridge,
                final_ridge=final_ridge,
                inverse_precision=inverse_precision,
                gram_precision=gram_precision,
            )
        gram = regularized_gram(matrix, ridge, gram_precision)
        if factor_kind == "full":
            lower = torch.linalg.cholesky(gram)
        elif factor_kind == "block_torch":
            lower = block_torch_factor(gram)
        else:
            lower = owned_block_factor(gram)
        if solve_kind == "torch":
            return torch.linalg.solve_triangular(
                lower, matrix.mT, upper=False
            ).mT
        return owned_solve(matrix, lower)
    function.__name__ = f"cqr_{factor_kind}_{solve_kind}"
    return function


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
    variants = [("production", ORIGINAL_CQR, ORIGINAL_LEAF)]
    for factor, solve in (
        ("full", "owned"),
        ("block_torch", "torch"),
        ("block_torch", "owned"),
        ("block_owned", "torch"),
        ("block_owned", "owned"),
    ):
        variants.append((f"{factor}_{solve}", make_cqr(factor, solve), leaf))
    for _, cqr, leaf_fn in variants:
        parent(data, cqr, leaf_fn)
    torch.cuda.synchronize()
    samples = {name: [] for name, _, _ in variants}
    for pair in range(12):
        order = variants if pair % 2 == 0 else reversed(variants)
        for name, cqr, leaf_fn in order:
            clear_l2_cache()
            begin, end = torch.cuda.Event(True), torch.cuda.Event(True)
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
