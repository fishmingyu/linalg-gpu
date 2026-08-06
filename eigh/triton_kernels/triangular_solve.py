from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.language.extra import cuda as tl_cuda


@triton.jit
def _inverse_diagonal_64_kernel(
    lower,
    inverse,
    rank: tl.constexpr,
    blocks: tl.constexpr,
    block: tl.constexpr,
):
    program = tl.program_id(0)
    batch = program // blocks
    block_index = program - batch * blocks
    start = block_index * block
    axis = tl.arange(0, block)
    result = tl.zeros((block, block), tl.float32)

    tl_cuda.gdc_wait()
    for pivot in tl.static_range(0, block):
        coefficients = tl.load(
            lower
            + batch * rank * rank
            + (start + pivot) * rank
            + start
            + axis
        ).to(tl.float32)
        correction = tl.sum(
            tl.where(axis < pivot, coefficients, 0.0)[:, None] * result,
            axis=0,
        )
        diagonal = tl.sum(
            tl.where(axis == pivot, coefficients, 0.0), axis=0
        )
        value = (tl.where(axis == pivot, 1.0, 0.0) - correction) / diagonal
        result = tl.where(axis[:, None] == pivot, value[None, :], result)

    offsets = (
        batch * rank * rank
        + (start + axis[:, None]) * rank
        + start
        + axis[None, :]
    )
    tl.store(inverse + offsets, result)
    tl_cuda.gdc_launch_dependents()


def inverse_diagonal_64_(
    lower: torch.Tensor,
    inverse: torch.Tensor,
    *,
    use_pdl: bool = True,
) -> torch.Tensor:
    """Write the inverses of all 64x64 diagonal blocks into ``inverse``."""
    if lower.shape != inverse.shape or lower.ndim != 3:
        raise ValueError("lower and inverse must have the same rank-3 shape")
    batch, rank, width = lower.shape
    if rank != width or rank not in (128, 256):
        raise ValueError("rank must be 128 or 256")
    if lower.dtype is not torch.float32 or inverse.dtype is not torch.float32:
        raise ValueError("lower and inverse must be torch.float32")
    if not lower.is_cuda or not inverse.is_cuda:
        raise ValueError("lower and inverse must be CUDA tensors")
    if not lower.is_contiguous() or not inverse.is_contiguous():
        raise ValueError("lower and inverse must be contiguous")
    blocks = rank // 64
    launch_pdl = bool(use_pdl and torch.cuda.get_device_capability()[0] >= 9)
    _inverse_diagonal_64_kernel[(batch * blocks,)](
        lower,
        inverse,
        rank=rank,
        blocks=blocks,
        block=64,
        num_warps=8,
        num_stages=1,
        launch_pdl=launch_pdl,
    )
    return inverse


@triton.jit
def _lower_trsm_fused_kernel(
    matrix,
    lower,
    output,
    n: tl.constexpr,
    k: tl.constexpr,
    block_n: tl.constexpr,
    block_k: tl.constexpr,
):
    """Solve all diagonal blocks for a row tile in one launch.

    The user-facing matrix is row-major ``(batch, n, k)``.  Keeping a tile of
    rows, rather than a tile of transposed RHS columns, makes every global load
    contiguous and keeps the already solved prefix resident across blocks.
    """
    batch = tl.program_id(0)
    row_tile = tl.program_id(1)
    rows = row_tile * block_n + tl.arange(0, block_n)
    features = tl.arange(0, k)
    local = tl.arange(0, block_k)
    row_mask = rows < n
    result = tl.zeros((block_n, k), tl.float32)

    tl_cuda.gdc_wait()
    for block_start in tl.static_range(0, k, block_k):
        solve_features = block_start + local
        rhs = tl.load(
            matrix
            + batch * n * k
            + rows[:, None] * k
            + solve_features[None, :],
            mask=row_mask[:, None],
            other=0.0,
        ).to(tl.float32)

        if block_start > 0:
            lower_previous = tl.load(
                lower
                + batch * k * k
                + solve_features[:, None] * k
                + features[None, :],
                mask=features[None, :] < block_start,
                other=0.0,
            ).to(tl.float32)
            rhs -= tl.dot(
                result,
                tl.trans(lower_previous),
                input_precision="tf32x3",
            )

        diagonal = tl.load(
            lower
            + batch * k * k
            + solve_features[:, None] * k
            + solve_features[None, :]
        ).to(tl.float32)
        solved = tl.zeros((block_n, block_k), tl.float32)
        for pivot in tl.static_range(0, block_k):
            coefficients = tl.sum(
                tl.where(local[:, None] == pivot, diagonal, 0.0), axis=0
            )
            correction = tl.sum(
                solved * tl.where(local < pivot, coefficients, 0.0)[None, :],
                axis=1,
            )
            rhs_value = tl.sum(
                tl.where(local[None, :] == pivot, rhs, 0.0), axis=1
            )
            diagonal_value = tl.sum(
                tl.where(local == pivot, coefficients, 0.0), axis=0
            )
            value = (rhs_value - correction) / diagonal_value
            solved = tl.where(local[None, :] == pivot, value[:, None], solved)

        # Scatter the small solved block into the resident full-width tile.
        expanded = tl.sum(
            tl.where(
                features[None, :, None]
                == solve_features[None, None, :],
                solved[:, None, :],
                0.0,
            ),
            axis=2,
        )
        result += expanded

    tl.store(
        output + batch * n * k + rows[:, None] * k + features[None, :],
        result,
        mask=row_mask[:, None],
    )
    tl_cuda.gdc_launch_dependents()


@triton.jit
def _lower_trsm_block_kernel(
    matrix,
    lower,
    output,
    n: tl.constexpr,
    k: tl.constexpr,
    block_start: tl.constexpr,
    previous_pad: tl.constexpr,
    block_k: tl.constexpr,
    block_n: tl.constexpr,
):
    """Solve one 32-row block of ``L Y = X.T``.

    ``matrix`` and ``output`` use the user-facing ``(batch, n, k)`` layout.
    The update against previously solved blocks uses tensor cores; the small
    diagonal block is solved by FP32 forward substitution in registers.
    """
    batch = tl.program_id(0)
    column_tile = tl.program_id(1)
    solve_rows = block_start + tl.arange(0, block_k)
    columns = column_tile * block_n + tl.arange(0, block_n)
    row_axis = tl.arange(0, block_k)

    rhs = tl.load(
        matrix
        + batch * n * k
        + columns[None, :] * k
        + solve_rows[:, None],
        mask=columns[None, :] < n,
        other=0.0,
    ).to(tl.float32)

    if block_start > 0:
        previous = tl.arange(0, previous_pad)
        previous_mask = previous < block_start
        lower_previous = tl.load(
            lower
            + batch * k * k
            + solve_rows[:, None] * k
            + previous[None, :],
            mask=previous_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        solved_previous = tl.load(
            output
            + batch * n * k
            + columns[None, :] * k
            + previous[:, None],
            mask=previous_mask[:, None] & (columns[None, :] < n),
            other=0.0,
        ).to(tl.float32)
        rhs -= tl.dot(
            lower_previous,
            solved_previous,
            input_precision="tf32x3",
        )

    diagonal = tl.load(
        lower
        + batch * k * k
        + solve_rows[:, None] * k
        + solve_rows[None, :]
    ).to(tl.float32)
    result = tl.zeros((block_k, block_n), tl.float32)
    for local_row in tl.static_range(0, block_k):
        diagonal_row = tl.sum(
            tl.where(row_axis[:, None] == local_row, diagonal, 0.0),
            axis=0,
        )
        coefficients = tl.where(
            row_axis < local_row,
            diagonal_row,
            0.0,
        )
        correction = tl.sum(coefficients[:, None] * result, axis=0)
        rhs_row = tl.sum(
            tl.where(row_axis[:, None] == local_row, rhs, 0.0),
            axis=0,
        )
        diagonal_value = tl.sum(
            tl.where(row_axis == local_row, diagonal_row, 0.0),
            axis=0,
        )
        value = (rhs_row - correction) / diagonal_value
        result = tl.where(row_axis[:, None] == local_row, value[None, :], result)

    tl.store(
        output
        + batch * n * k
        + columns[None, :] * k
        + solve_rows[:, None],
        result,
        mask=(columns[None, :] < n),
    )


def triton_solve_lower(matrix: torch.Tensor, lower: torch.Tensor) -> torch.Tensor:
    """Return ``solve(lower, matrix.mT).mT`` for fixed spectral-split shapes."""
    if matrix.ndim != 3 or lower.ndim != 3:
        raise ValueError("matrix and lower must be rank-3 tensors")
    batch, n, k = matrix.shape
    if lower.shape != (batch, k, k):
        raise ValueError("lower must have shape (batch, k, k)")
    if k not in (128, 256) or n not in (256, 512):
        raise ValueError("prototype supports n in {256, 512}, k in {128, 256}")
    if matrix.dtype != torch.float32 or lower.dtype != torch.float32:
        raise ValueError("matrix and lower must be torch.float32")
    if not matrix.is_cuda or not lower.is_cuda:
        raise ValueError("matrix and lower must be CUDA tensors")
    if not matrix.is_contiguous() or not lower.is_contiguous():
        raise ValueError("matrix and lower must be contiguous")

    block_k = 32
    block_n = 32
    output = torch.empty_like(matrix)
    grid = (batch, triton.cdiv(n, block_n))
    for block_start in range(0, k, block_k):
        previous_pad = max(16, triton.next_power_of_2(block_start))
        _lower_trsm_block_kernel[grid](
            matrix,
            lower,
            output,
            n=n,
            k=k,
            block_start=block_start,
            previous_pad=previous_pad,
            block_k=block_k,
            block_n=block_n,
            num_warps=4,
            num_stages=1,
        )
    return output


def triton_solve_lower_fused(
    matrix: torch.Tensor,
    lower: torch.Tensor,
    *,
    use_pdl: bool = True,
) -> torch.Tensor:
    """Single-launch row-tiled variant of ``triton_solve_lower``."""
    if matrix.ndim != 3 or lower.ndim != 3:
        raise ValueError("matrix and lower must be rank-3 tensors")
    batch, n, k = matrix.shape
    if lower.shape != (batch, k, k):
        raise ValueError("lower must have shape (batch, k, k)")
    if k not in (128, 256) or n not in (256, 512):
        raise ValueError("prototype supports n in {256, 512}, k in {128, 256}")
    if matrix.dtype is not torch.float32 or lower.dtype is not torch.float32:
        raise ValueError("matrix and lower must be torch.float32")
    if not matrix.is_cuda or not lower.is_cuda:
        raise ValueError("matrix and lower must be CUDA tensors")
    if not matrix.is_contiguous() or not lower.is_contiguous():
        raise ValueError("matrix and lower must be contiguous")

    block_n = 16
    block_k = 16
    output = torch.empty_like(matrix)
    launch_pdl = bool(use_pdl and torch.cuda.get_device_capability()[0] >= 9)
    _lower_trsm_fused_kernel[(batch, triton.cdiv(n, block_n))](
        matrix,
        lower,
        output,
        n=n,
        k=k,
        block_n=block_n,
        block_k=block_k,
        num_warps=8,
        num_stages=1,
        launch_pdl=launch_pdl,
    )
    return output
