"""Leverage-column range seeds for structured n1024 spectral recursion."""

from __future__ import annotations

from contextlib import contextmanager
import statistics

import torch

import reference as ref
import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.e448_robust_spectral1024 import owned_raw
from research.tmp_mixed1024_owned import mixed_labels
from utils import clear_l2_cache


@torch.no_grad()
def leverage_finish(
    matrix: torch.Tensor,
    eye: torch.Tensor,
    low_projector: torch.Tensor,
    low: torch.Tensor,
    *,
    range_iterations: int,
    reorthogonalize_every: int,
    orthogonalize_fn,
    power_range_iteration: bool,
    high_iterations: int,
    direct_complement: bool,
    normalize_high: bool,
    high_leverage: bool,
):
    batch, n, rank = low.shape
    low_indices = low_projector.diagonal(dim1=-2, dim2=-1).topk(
        rank, dim=-1
    ).indices
    low = low_projector.gather(
        2, low_indices[:, None, :].expand(-1, n, -1)
    ).contiguous()
    if power_range_iteration:
        operator = low_projector
        power = 1
        while power < reorthogonalize_every:
            operator = operator @ operator
            power *= 2
        for _ in range(range_iterations // reorthogonalize_every):
            low = operator @ low
            low = orthogonalize_fn(
                low,
                passes=1,
                ridge=1.0e-6,
                final_ridge=1.0e-8,
                inverse_precision="highest",
            )
    else:
        for iteration in range(range_iterations):
            low = low_projector @ low
            if (iteration + 1) % reorthogonalize_every == 0:
                low = orthogonalize_fn(
                    low,
                    passes=1,
                    ridge=1.0e-6,
                    final_ridge=1.0e-8,
                    inverse_precision="highest",
                )
            else:
                sub.normalize_columns_(low)

    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    if direct_complement:
        high = eye[:, :, rank:] - low @ low[:, rank:, :].mT
        high = torch.baddbmm(
            high, low, low.mT @ high, beta=1.0, alpha=-1.0
        )
    else:
        high_projector = eye - low_projector
        if high_leverage:
            high_indices = high_projector.diagonal(
                dim1=-2, dim2=-1
            ).topk(n - rank, dim=-1).indices
            high = high_projector.gather(
                2, high_indices[:, None, :].expand(-1, n, -1)
            ).contiguous()
        else:
            high = eye[:, :, rank:].clone()
        torch.set_float32_matmul_precision(previous)
        for _ in range(high_iterations):
            high = high_projector @ high
            if normalize_high:
                sub.normalize_columns_(high)
        torch.set_float32_matmul_precision("highest")
        high -= low @ (low.mT @ high)
    torch.set_float32_matmul_precision(previous)
    high = orthogonalize_fn(
        high,
        passes=1,
        ridge=1.0e-6,
        final_ridge=1.0e-8,
        inverse_precision="highest",
    )
    basis = torch.cat((low, high), dim=-1)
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
def patched(high_leverage: bool):
    original = sub._asymmetric_split_finish

    def replacement(*args, **kwargs):
        return leverage_finish(*args, **kwargs, high_leverage=high_leverage)

    sub._asymmetric_split_finish = replacement
    try:
        yield
    finally:
        sub._asymmetric_split_finish = original


def call(matrix: torch.Tensor, high_leverage: bool):
    with patched(high_leverage):
        return owned_raw(matrix)


def timed(function, repeats=3):
    function()
    torch.cuda.synchronize()
    samples = []
    for _ in range(repeats):
        clear_l2_cache()
        begin = torch.cuda.Event(True)
        end = torch.cuda.Event(True)
        begin.record()
        output = function()
        end.record()
        end.synchronize()
        samples.append(begin.elapsed_time(end))
        del output
    return statistics.median(samples), samples


@torch.no_grad()
def main():
    seed = benchmark_input_seed(770002)
    data = generate_input(60, 1024, 2, seed, "mixed")
    labels = mixed_labels(60, 1024, seed)
    profiles = ("spectrum", "psd", "rankdef", "nearrank", "band")
    for high_leverage in (False, True):
        union = torch.zeros_like(labels, dtype=torch.bool)
        for profile in profiles:
            mask = labels == ref._MIXED_PROFILES.index(profile)
            union |= mask
            matrix = data[mask].contiguous()
            try:
                median, samples = timed(
                    lambda m=matrix, h=high_leverage: call(m, h)
                )
                output = call(matrix, high_leverage)
                print(
                    f"high_leverage={high_leverage} profile={profile:10s} "
                    f"batch={matrix.shape[0]} median={median:.4f} "
                    f"samples={samples} check={check_implementation(matrix, output)}",
                    flush=True,
                )
            except Exception as error:
                torch.cuda.synchronize()
                print(
                    f"high_leverage={high_leverage} profile={profile:10s} "
                    f"ERROR {type(error).__name__}: {error}",
                    flush=True,
                )
        matrix = data[union].contiguous()
        try:
            median, samples = timed(
                lambda h=high_leverage: call(matrix, h), repeats=5
            )
            output = call(matrix, high_leverage)
            print(
                f"high_leverage={high_leverage} profile=union batch={matrix.shape[0]} "
                f"median={median:.4f} samples={samples} "
                f"check={check_implementation(matrix, output)}",
                flush=True,
            )
        except Exception as error:
            torch.cuda.synchronize()
            print(
                f"high_leverage={high_leverage} profile=union "
                f"ERROR {type(error).__name__}: {error}",
                flush=True,
            )


if __name__ == "__main__":
    main()
