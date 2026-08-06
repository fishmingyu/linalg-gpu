from __future__ import annotations

import torch
import triton
import triton.language as tl

from triton_kernels.jacobi32 import jacobi_diagonalize_32


_N = 512
_BLOCK = 16
_LOCAL = 2 * _BLOCK
_NUM_BLOCKS = _N // _BLOCK
_NUM_PAIRS = _NUM_BLOCKS // 2


@triton.jit
def _pair_for_round(pair, round_id, num_blocks: tl.constexpr):
    rotating = num_blocks - 1
    first = tl.where(pair == 0, rotating, (round_id + pair) % rotating)
    second = tl.where(pair == 0, round_id, (round_id - pair + rotating) % rotating)
    return first, second


@triton.jit
def _extract_principal_pairs_kernel(
    matrix,
    local_matrices,
    round_id,
    n: tl.constexpr,
    block: tl.constexpr,
    local: tl.constexpr,
    num_blocks: tl.constexpr,
    num_pairs: tl.constexpr,
):
    flat_pair = tl.program_id(0)
    batch = flat_pair // num_pairs
    pair = flat_pair - batch * num_pairs
    first, second = _pair_for_round(pair, round_id, num_blocks)

    axis = tl.arange(0, local)
    local_rows = axis[:, None]
    local_cols = axis[None, :]
    row_block = tl.where(local_rows < block, first, second)
    col_block = tl.where(local_cols < block, first, second)
    global_rows = row_block * block + local_rows % block
    global_cols = col_block * block + local_cols % block

    values = tl.load(matrix + batch * n * n + global_rows * n + global_cols)
    local_base = flat_pair * local * local
    tl.store(local_matrices + local_base + local_rows * local + local_cols, values)


@triton.jit
def _apply_similarity_round_kernel(
    matrix,
    rotations,
    output,
    round_id,
    n: tl.constexpr,
    block: tl.constexpr,
    local: tl.constexpr,
    num_blocks: tl.constexpr,
    num_pairs: tl.constexpr,
):
    batch = tl.program_id(0)
    row_pair = tl.program_id(1)
    col_pair = tl.program_id(2)
    if row_pair > col_pair:
        return

    row_first, row_second = _pair_for_round(row_pair, round_id, num_blocks)
    col_first, col_second = _pair_for_round(col_pair, round_id, num_blocks)
    axis = tl.arange(0, local)
    row_axis = axis[:, None]
    col_axis = axis[None, :]
    reduce_axis = axis[None, :]

    global_rows = tl.where(row_axis < block, row_first, row_second) * block + row_axis % block
    global_cols = tl.where(col_axis < block, col_first, col_second) * block + col_axis % block
    tile = tl.load(matrix + batch * n * n + global_rows * n + global_cols)

    row_rotation_base = (batch * num_pairs + row_pair) * local * local
    col_rotation_base = (batch * num_pairs + col_pair) * local * local
    rotation_rows = tl.load(rotations + row_rotation_base + row_axis * local + reduce_axis)
    rotation_cols = tl.load(rotations + col_rotation_base + row_axis * local + col_axis)
    left = tl.dot(tl.trans(rotation_rows), tile, input_precision="tf32")
    transformed = tl.dot(left, rotation_cols, input_precision="tf32")

    is_diagonal = row_pair == col_pair
    transformed = tl.where(is_diagonal, 0.5 * (transformed + tl.trans(transformed)), transformed)
    tl.store(output + batch * n * n + global_rows * n + global_cols, transformed)

    transpose_rows = global_cols.trans()
    transpose_cols = global_rows.trans()
    tl.store(
        output + batch * n * n + transpose_rows * n + transpose_cols,
        tl.trans(transformed),
        mask=row_pair < col_pair,
    )


@triton.jit
def _apply_vectors_round_kernel(
    vectors,
    rotations,
    output,
    round_id,
    n: tl.constexpr,
    block: tl.constexpr,
    local: tl.constexpr,
    num_blocks: tl.constexpr,
    num_pairs: tl.constexpr,
):
    batch = tl.program_id(0)
    row_tile = tl.program_id(1)
    col_pair = tl.program_id(2)
    col_first, col_second = _pair_for_round(col_pair, round_id, num_blocks)

    axis = tl.arange(0, local)
    rows = row_tile * local + axis[:, None]
    local_cols = axis[None, :]
    global_cols = tl.where(local_cols < block, col_first, col_second) * block + local_cols % block
    tile = tl.load(vectors + batch * n * n + rows * n + global_cols)

    rotation_base = (batch * num_pairs + col_pair) * local * local
    rotation = tl.load(rotations + rotation_base + axis[:, None] * local + axis[None, :])
    # Q orthogonality is a hard checker gate; tf32x3 keeps the accumulated
    # basis close to FP32 while still using tensor-core dot products.
    transformed = tl.dot(tile, rotation, input_precision="tf32x3")
    tl.store(output + batch * n * n + rows * n + global_cols, transformed)


def block_jacobi_round_512(
    matrix: torch.Tensor,
    vectors: torch.Tensor,
    round_id: int,
    *,
    local_sweeps: int = 6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply one 16-pair block-Jacobi round to 512x512 matrix batches."""
    if matrix.ndim != 3 or matrix.shape[-2:] != (_N, _N):
        raise ValueError(f"expected matrix shape (batch, 512, 512), got {tuple(matrix.shape)}")
    if vectors.shape != matrix.shape:
        raise ValueError("vectors must have the same shape as matrix")
    if matrix.dtype != torch.float32 or vectors.dtype != torch.float32:
        raise ValueError("matrix and vectors must be torch.float32")
    if not matrix.is_cuda or not vectors.is_cuda:
        raise ValueError("matrix and vectors must be CUDA tensors")
    if not 0 <= round_id < _NUM_BLOCKS - 1:
        raise ValueError(f"round_id must be in [0, {_NUM_BLOCKS - 2}]")

    batch = matrix.shape[0]
    local_matrices = torch.empty(
        (batch * _NUM_PAIRS, _LOCAL, _LOCAL), device=matrix.device, dtype=torch.float32
    )
    _extract_principal_pairs_kernel[(batch * _NUM_PAIRS,)](
        matrix,
        local_matrices,
        round_id,
        n=_N,
        block=_BLOCK,
        local=_LOCAL,
        num_blocks=_NUM_BLOCKS,
        num_pairs=_NUM_PAIRS,
        num_warps=8,
    )
    rotations, _ = jacobi_diagonalize_32(local_matrices, num_sweeps=local_sweeps)

    matrix_out = torch.empty_like(matrix)
    vectors_out = torch.empty_like(vectors)
    _apply_similarity_round_kernel[(batch, _NUM_PAIRS, _NUM_PAIRS)](
        matrix,
        rotations,
        matrix_out,
        round_id,
        n=_N,
        block=_BLOCK,
        local=_LOCAL,
        num_blocks=_NUM_BLOCKS,
        num_pairs=_NUM_PAIRS,
        num_warps=8,
    )
    _apply_vectors_round_kernel[(batch, _NUM_PAIRS, _NUM_PAIRS)](
        vectors,
        rotations,
        vectors_out,
        round_id,
        n=_N,
        block=_BLOCK,
        local=_LOCAL,
        num_blocks=_NUM_BLOCKS,
        num_pairs=_NUM_PAIRS,
        num_warps=8,
    )
    return matrix_out, vectors_out


def identity_vectors_512(batch: int, device: torch.device) -> torch.Tensor:
    return torch.eye(_N, device=device, dtype=torch.float32).expand(batch, _N, _N).clone()
