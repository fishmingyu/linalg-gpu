"""Sparse compact-WY replay for the E300 n1024 B32 reflector chain."""

from __future__ import annotations

import statistics

import torch
import triton
import triton.language as tl

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.e299_band32_n1024_reduction import reduce
from research.e300_exact1024_band32 import tridiag_solve
from utils import clear_l2_cache


@triton.jit
def build_factors(reflectors, factors):
    batch = tl.program_id(0)
    window_id = tl.program_id(1)
    spatial_block = tl.program_id(2)
    local_row = tl.arange(0, 64)
    rank = tl.arange(0, 32)
    high_column = 1021 - window_id * 32
    column = high_column - rank
    block_count = (1024 - column - 2 + 31) // 32
    active = (column >= 0) & (spatial_block < block_count)
    reflector_lane = local_row[:, None] - (31 - rank[None, :])
    support = column[None, :] + 1 + spatial_block * 32
    reflector_mask = (
        active[None, :]
        & (reflector_lane >= 0)
        & (reflector_lane < 32)
        & (support + reflector_lane < 1024)
    )
    address = (
        reflectors
        + batch * 1024 * 32 * 64
        + (column[None, :] * 32 + spatial_block) * 64
        + reflector_lane
    )
    vectors = tl.load(address, mask=reflector_mask, other=0.0)
    gram = tl.dot(tl.trans(vectors), vectors, input_precision="ieee")
    row = rank[:, None]
    col = rank[None, :]
    triangular = tl.where(
        (row == col) & active[:, None], 2.0, 0.0
    ).to(tl.float32)
    for current_column in tl.static_range(1, 32):
        gram_column = tl.sum(
            tl.where(col == current_column, gram, 0.0), axis=1
        )
        overlap = tl.sum(
            tl.where(
                col < current_column,
                triangular * gram_column[None, :],
                0.0,
            ),
            axis=1,
        )
        triangular = tl.where(
            (col == current_column) & (row < current_column),
            (-2.0 * overlap)[:, None],
            triangular,
        )
    factor_base = (
        (batch * 32 + window_id) * 32 + spatial_block
    ) * 32 * 32
    tl.store(factors + factor_base + row * 32 + col, triangular)


@triton.jit
def replay_kernel(
    q,
    reflectors,
    factors,
    block_cols: tl.constexpr,
):
    batch = tl.program_id(0)
    column_tile = tl.program_id(1)
    local_row = tl.arange(0, 64)
    rank = tl.arange(0, 32)
    columns = column_tile * block_cols + tl.arange(0, block_cols)
    column_mask = columns < 1024
    q_base = batch * 1024 * 1024

    for window_id in tl.range(0, 32):
        high_column = 1021 - window_id * 32
        low_column = tl.maximum(0, high_column - 31)
        block_limit = (1024 - low_column - 2 + 31) // 32
        for spatial_block in tl.range(0, block_limit):
            column = high_column - rank
            block_count = (1024 - column - 2 + 31) // 32
            active = (column >= 0) & (spatial_block < block_count)
            union_start = high_column - 30 + spatial_block * 32
            reflector_lane = local_row[:, None] - (31 - rank[None, :])
            support = column[None, :] + 1 + spatial_block * 32
            reflector_mask = (
                active[None, :]
                & (reflector_lane >= 0)
                & (reflector_lane < 32)
                & (support + reflector_lane < 1024)
            )
            address = (
                reflectors
                + batch * 1024 * 32 * 64
                + (column[None, :] * 32 + spatial_block) * 64
                + reflector_lane
            )
            vectors = tl.load(address, mask=reflector_mask, other=0.0)
            factor_base = (
                (batch * 32 + window_id) * 32 + spatial_block
            ) * 32 * 32
            factor_row = rank[:, None]
            factor_col = rank[None, :]
            triangular = tl.load(
                factors + factor_base + factor_row * 32 + factor_col
            )
            rows = union_start + local_row
            row_mask = (rows >= 0) & (rows < 1024)
            tile = tl.load(
                q + q_base + rows[:, None] * 1024 + columns[None, :],
                mask=row_mask[:, None] & column_mask[None, :],
                other=0.0,
            )
            projection = tl.dot(
                tl.trans(vectors), tile, input_precision="tf32x3"
            )
            transformed = tl.dot(
                tl.trans(triangular), projection, input_precision="tf32x3"
            )
            tile -= tl.dot(
                vectors, transformed, input_precision="tf32x3"
            )
            tl.store(
                q + q_base + rows[:, None] * 1024 + columns[None, :],
                tile,
                mask=row_mask[:, None] & column_mask[None, :],
            )


@torch.no_grad()
def sparse_replay(vectors: torch.Tensor, reflectors: torch.Tensor):
    batch = vectors.shape[0]
    factors = torch.empty(
        (batch, 32, 32, 32, 32),
        device=vectors.device,
        dtype=torch.float32,
    )
    build_factors[(batch, 32, 32)](
        reflectors, factors, num_warps=4, num_stages=1
    )
    output = vectors.clone()
    replay_kernel[(batch, 16)](
        output,
        reflectors,
        factors,
        block_cols=64,
        num_warps=8,
        num_stages=1,
    )
    return output


@torch.no_grad()
def exact(matrix: torch.Tensor):
    band, panels = sub.dense_to_band32(
        matrix, precision="tf32x3", save_panels=True
    )
    tridiagonal, reflectors = reduce(band)
    vectors, values = tridiag_solve(tridiagonal)
    vectors = sparse_replay(vectors, reflectors)
    vectors = sub.dense_panel_backtransform(
        vectors, panels, precision="highest"
    )
    return vectors, values


def timed(fn, repeats=5):
    fn()
    torch.cuda.synchronize()
    samples = []
    for _ in range(repeats):
        clear_l2_cache()
        begin = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        begin.record()
        result = fn()
        end.record()
        end.synchronize()
        samples.append(begin.elapsed_time(end))
        del result
    return statistics.median(samples), samples


@torch.no_grad()
def main():
    data = generate_input(
        60, 1024, 2, benchmark_input_seed(770002), "mixed"
    )
    _, repeated, _, stats = sub._e094_fused_n1024_route(data)
    dynamic = stats[:, 3] / stats[:, 2].clamp_min(1.0e-30)
    ratio = stats[:, 0] / stats[:, 1].clamp_min(1.0e-30).sqrt()
    dense = (
        (dynamic > 1.0e3)
        & (dynamic < 1.0e6)
        & (ratio.abs() < 0.5)
    )
    matrix = data[~(dense | repeated)].contiguous()
    band, panels = sub.dense_to_band32(
        matrix, precision="tf32x3", save_panels=True
    )
    tridiagonal, reflectors = reduce(band)
    vectors, values = tridiag_solve(tridiagonal)
    for name, fn in (
        ("sparse_replay", lambda: sparse_replay(vectors, reflectors)),
        ("complete", lambda: exact(matrix)),
    ):
        median, samples = timed(fn)
        print(f"{name:14s} median={median:.4f} samples={samples}")
    output = exact(matrix)
    good, message = check_implementation(matrix, output)
    print(f"check={good} {message}")


if __name__ == "__main__":
    main()
