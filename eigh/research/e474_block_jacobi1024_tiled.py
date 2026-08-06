"""Tiled round-robin B64 Jacobi prototype for n1024.

Each round is reduced to: pack local 128x128 principal blocks, local EVD,
one right transform of A, one left transform of A, and one right transform of
Q.  All disjoint pairs execute in a single grid rather than Python-side BMMs.
"""

from __future__ import annotations

import statistics

import torch
import triton
import triton.language as tl

import submission as sub
from reference import check_implementation, generate_input
from research.e473_block_jacobi1024_math import round_robin
from utils import clear_l2_cache


N = 1024
BLOCK = 64
LOCAL = 128
PAIRS = 8


@triton.jit
def pack_principal128(
    matrix, left_blocks, right_blocks, output,
    pairs: tl.constexpr, n: tl.constexpr, local: tl.constexpr,
):
    packed = tl.program_id(0)
    batch = packed // pairs
    pair = packed - batch * pairs
    lane = tl.arange(0, local)
    left = tl.load(left_blocks + pair)
    right = tl.load(right_blocks + pair)
    indices = tl.where(
        lane < 64, left * 64 + lane, right * 64 + lane - 64
    )
    values = tl.load(
        matrix + batch * n * n
        + indices[:, None] * n + indices[None, :]
    )
    tl.store(
        output + packed * local * local
        + lane[:, None] * local + lane[None, :], values
    )


@triton.jit
def transform_columns128(
    matrix, rotations, left_blocks, right_blocks, output,
    pairs: tl.constexpr, n: tl.constexpr, local: tl.constexpr,
    row_tile: tl.constexpr, precision: tl.constexpr,
):
    batch = tl.program_id(0)
    pair = tl.program_id(1)
    row_block = tl.program_id(2)
    rows = row_block * row_tile + tl.arange(0, row_tile)
    lane = tl.arange(0, local)
    left = tl.load(left_blocks + pair)
    right = tl.load(right_blocks + pair)
    columns = tl.where(
        lane < 64, left * 64 + lane, right * 64 + lane - 64
    )
    source = tl.load(
        matrix + batch * n * n + rows[:, None] * n + columns[None, :]
    )
    rotation = tl.load(
        rotations + (batch * pairs + pair) * local * local
        + lane[:, None] * local + lane[None, :]
    )
    if precision == 2:
        result = tl.dot(source, rotation, input_precision="tf32x3")
    elif precision == 1:
        result = tl.dot(source, rotation, input_precision="tf32")
    else:
        result = tl.dot(source, rotation, input_precision="ieee")
    tl.store(
        output + batch * n * n + rows[:, None] * n + columns[None, :],
        result,
    )


@triton.jit
def transform_rows128(
    matrix, rotations, left_blocks, right_blocks, output,
    pairs: tl.constexpr, n: tl.constexpr, local: tl.constexpr,
    column_tile: tl.constexpr, precision: tl.constexpr,
):
    batch = tl.program_id(0)
    pair = tl.program_id(1)
    column_block = tl.program_id(2)
    columns = column_block * column_tile + tl.arange(0, column_tile)
    lane = tl.arange(0, local)
    left = tl.load(left_blocks + pair)
    right = tl.load(right_blocks + pair)
    rows = tl.where(
        lane < 64, left * 64 + lane, right * 64 + lane - 64
    )
    source = tl.load(
        matrix + batch * n * n + rows[:, None] * n + columns[None, :]
    )
    rotation_t = tl.load(
        rotations + (batch * pairs + pair) * local * local
        + lane[None, :] * local + lane[:, None]
    )
    if precision == 2:
        result = tl.dot(rotation_t, source, input_precision="tf32x3")
    elif precision == 1:
        result = tl.dot(rotation_t, source, input_precision="tf32")
    else:
        result = tl.dot(rotation_t, source, input_precision="ieee")
    tl.store(
        output + batch * n * n + rows[:, None] * n + columns[None, :],
        result,
    )


def local_eigh(packed, solver):
    flat = packed.flatten(0, 1).contiguous()
    if solver == "torch":
        _, rotations = torch.linalg.eigh(flat)
    else:
        rotations, _ = sub._e196_lapack_n128_leaf_eigh(flat)
    overlap = rotations[:, :BLOCK, :].square().sum(dim=1)
    assignment = overlap.argsort(dim=1, descending=True)
    rotations = rotations.gather(
        2, assignment[:, None, :].expand(-1, LOCAL, -1)
    )
    return rotations.reshape(packed.shape[0], PAIRS, LOCAL, LOCAL)


@torch.no_grad()
def tiled_round(matrix, vectors, pairs, solver="torch", precision=2):
    batch = matrix.shape[0]
    left = torch.tensor(
        [pair[0] for pair in pairs], device=matrix.device, dtype=torch.int32
    )
    right = torch.tensor(
        [pair[1] for pair in pairs], device=matrix.device, dtype=torch.int32
    )
    packed = torch.empty(
        (batch, PAIRS, LOCAL, LOCAL), device=matrix.device
    )
    pack_principal128[(batch * PAIRS,)](
        matrix, left, right, packed,
        pairs=PAIRS, n=N, local=LOCAL, num_warps=8, num_stages=1,
    )
    rotations = local_eigh(packed, solver)
    right_matrix = torch.empty_like(matrix)
    grid = (batch, PAIRS, N // 64)
    transform_columns128[grid](
        matrix, rotations, left, right, right_matrix,
        pairs=PAIRS, n=N, local=LOCAL, row_tile=64,
        precision=precision, num_warps=8, num_stages=2,
    )
    next_matrix = torch.empty_like(matrix)
    transform_rows128[grid](
        right_matrix, rotations, left, right, next_matrix,
        pairs=PAIRS, n=N, local=LOCAL, column_tile=64,
        precision=precision, num_warps=8, num_stages=2,
    )
    next_vectors = torch.empty_like(vectors)
    transform_columns128[grid](
        vectors, rotations, left, right, next_vectors,
        pairs=PAIRS, n=N, local=LOCAL, row_tile=64,
        precision=precision, num_warps=8, num_stages=2,
    )
    return next_matrix, next_vectors


@torch.no_grad()
def tiled_sweep(matrix, vectors, schedule, solver="torch", precision=2):
    for pairs in schedule:
        matrix, vectors = tiled_round(
            matrix, vectors, pairs, solver=solver, precision=precision
        )
    return matrix, vectors


def off_ratio(matrix):
    diagonal = torch.diag_embed(matrix.diagonal(dim1=-2, dim2=-1))
    return ((matrix - diagonal).square().sum() / matrix.square().sum()).sqrt().item()


@torch.no_grad()
def run(data, solver, precision, sweeps=6):
    batch = data.shape[0]
    matrix = data.clone()
    vectors = torch.eye(N, device=data.device).expand(batch, -1, -1).clone()
    schedule = round_robin(N // BLOCK)
    for sweep_index in range(1, sweeps + 1):
        begin, end = torch.cuda.Event(True), torch.cuda.Event(True)
        begin.record()
        matrix, vectors = tiled_sweep(
            matrix, vectors, schedule, solver=solver, precision=precision
        )
        end.record()
        end.synchronize()
        values, order = matrix.diagonal(dim1=-2, dim2=-1).sort(dim=-1)
        ordered_vectors = vectors.gather(
            2, order[:, None, :].expand(-1, N, -1)
        )
        check = check_implementation(data, (ordered_vectors, values))
        print(
            f"solver={solver} precision={precision} sweep={sweep_index} "
            f"elapsed={begin.elapsed_time(end):.6f} off={off_ratio(matrix):.8g} "
            f"check={check}", flush=True,
        )
        if check[0]:
            break


@torch.no_grad()
def main():
    data = generate_input(4, N, 2, 770044, "mixed")
    # Compile and separately measure one round's local solvers.
    schedule = round_robin(N // BLOCK)
    pairs = schedule[0]
    left = torch.tensor([x[0] for x in pairs], device=data.device, dtype=torch.int32)
    right = torch.tensor([x[1] for x in pairs], device=data.device, dtype=torch.int32)
    packed = torch.empty((4, PAIRS, LOCAL, LOCAL), device=data.device)
    pack_principal128[(4 * PAIRS,)](
        data, left, right, packed,
        pairs=PAIRS, n=N, local=LOCAL, num_warps=8, num_stages=1,
    )
    for solver in ("torch", "owned"):
        local_eigh(packed, solver)
        torch.cuda.synchronize()
        samples = []
        for _ in range(11):
            clear_l2_cache()
            begin, end = torch.cuda.Event(True), torch.cuda.Event(True)
            begin.record()
            local_eigh(packed, solver)
            end.record()
            end.synchronize()
            samples.append(begin.elapsed_time(end))
        print(
            f"local solver={solver} median={statistics.median(samples):.6f} "
            f"samples={samples}", flush=True,
        )
    run(data, "torch", 2)
    run(data, "owned", 2)


if __name__ == "__main__":
    main()
