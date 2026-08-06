"""Fuse LAPACK-even root final low-CQR and complement into one complete QR."""

from __future__ import annotations

from contextlib import contextmanager
import statistics

import torch

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


@torch.no_grad()
def compact_root_split(
    matrix: torch.Tensor,
    *,
    cholesky_fn,
    normalize_fn,
    keep_mid_cqr: bool = True,
    **_,
):
    batch, n, _ = matrix.shape
    rank = n // 2
    eye = torch.eye(n, device=matrix.device).expand(batch, -1, -1)
    sign = matrix / 1.2
    for _ in range(3):
        square = sign @ sign
        sign = torch.baddbmm(sign, sign, square, beta=1.5, alpha=-0.5)
    zero_rank = 0.5 * (
        n - sign.diagonal(dim1=-2, dim2=-1).sum(dim=-1)
    )
    center = (rank - zero_rank) * (1.1 / rank)
    sign = sign - (3.4 * center)[:, None, None] * eye
    projector = 0.5 * (eye - sign)
    projector = projector @ projector
    projector = projector @ projector

    low = eye[:, :, :rank].clone()
    low = projector @ low
    normalize_fn(low)
    low = projector @ low
    if keep_mid_cqr:
        low = cholesky_fn(
            low, passes=1, ridge=1.0e-6, inverse_precision="high"
        )
    else:
        normalize_fn(low)
    low = projector @ low

    # One QR factorization supplies both the stabilized low range and its
    # exact orthogonal complement.  The former route separately formed a
    # low Gram/POTRF/TRSM and then projected/factored a coordinate complement.
    basis = sub.mixed_qr_active(low.contiguous(), complete=True, module=None)
    transformed = basis.mT @ matrix @ basis
    children = torch.cat(
        (
            transformed[:, :rank, :rank],
            transformed[:, rank:, rank:],
        ),
        dim=0,
    ).contiguous()
    return basis, children


@contextmanager
def use_compact_root(keep_mid_cqr: bool):
    original = sub.reuse_zero_root_split
    try:
        sub.reuse_zero_root_split = (
            lambda matrix, **kwargs: compact_root_split(
                matrix, keep_mid_cqr=keep_mid_cqr, **kwargs
            )
        )
        yield
    finally:
        sub.reuse_zero_root_split = original


def timed(function, repeats=7, warmup=2):
    for _ in range(warmup):
        output = function()
        del output
    torch.cuda.synchronize()
    samples = []
    last = None
    for _ in range(repeats):
        clear_l2_cache()
        begin = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        begin.record()
        last = function()
        end.record()
        end.synchronize()
        samples.append(begin.elapsed_time(end))
    return statistics.median(samples), samples, last


def lapack_input(declared_seed: int):
    return generate_input(
        640,
        512,
        0,
        benchmark_input_seed(declared_seed),
        "lapack_dense_even_spectrum",
    )


@torch.no_grad()
def main():
    data = lapack_input(780001)
    configs = (("baseline", None), ("compact_cqr1", True), ("compact_nocqr", False))
    for name, keep in configs:
        if keep is None:
            median, samples, output = timed(lambda: sub.custom_kernel(data))
        else:
            with use_compact_root(keep):
                median, samples, output = timed(lambda: sub.custom_kernel(data))
        good, message = check_implementation(data, output)
        print(
            f"variant={name} median_ms={median:.6f} samples={samples} "
            f"correct={good} {message}",
            flush=True,
        )

    for declared_seed in (17, 5907, 99173, 20260703, 314159, 675891):
        matrix = lapack_input(declared_seed)
        with use_compact_root(True):
            output = sub.custom_kernel(matrix)
        good, message = check_implementation(matrix, output)
        print(
            f"seed={declared_seed} compact_cqr1_correct={good} {message}",
            flush=True,
        )


if __name__ == "__main__":
    main()
