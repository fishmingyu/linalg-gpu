from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.language.extra import cuda as tl_cuda


@triton.jit
def _normalize_columns_kernel(
    matrix,
    rows: tl.constexpr,
    columns: tl.constexpr,
    block_rows: tl.constexpr,
    block_columns: tl.constexpr,
):
    program = tl.program_id(0)
    column_blocks: tl.constexpr = triton.cdiv(columns, block_columns)
    batch = program // column_blocks
    column_block = program - batch * column_blocks
    row = tl.arange(0, block_rows)[:, None]
    column = column_block * block_columns + tl.arange(0, block_columns)[None, :]
    mask = (row < rows) & (column < columns)

    # When launched with launch_pdl=True, the preceding GEMM may still be
    # completing its independent tail.  The wait is a no-op for a regular
    # launch and is therefore safe on the fallback path too.
    tl_cuda.gdc_wait()
    offsets = batch * rows * columns + row * columns + column
    value = tl.load(matrix + offsets, mask=mask, other=0.0).to(tl.float32)
    inverse_norm = tl.rsqrt(
        tl.maximum(tl.sum(value * value, axis=0), 1.0e-40)
    )
    tl.store(matrix + offsets, value * inverse_norm, mask=mask)
    tl_cuda.gdc_launch_dependents()


def normalize_columns_(matrix: torch.Tensor, *, use_pdl: bool = True) -> torch.Tensor:
    """Normalize every column of a contiguous batched FP32 matrix in place."""
    if matrix.ndim != 3 or matrix.dtype is not torch.float32 or not matrix.is_cuda:
        raise ValueError("matrix must be a rank-3 CUDA torch.float32 tensor")
    if not matrix.is_contiguous():
        raise ValueError("matrix must be contiguous")
    batch, rows, columns = matrix.shape
    if rows > 1024:
        raise ValueError("the prototype supports at most 1024 rows")
    launch_pdl = bool(use_pdl and torch.cuda.get_device_capability()[0] >= 9)
    block_columns = 16
    _normalize_columns_kernel[(batch * triton.cdiv(columns, block_columns),)](
        matrix,
        rows=rows,
        columns=columns,
        block_rows=triton.next_power_of_2(rows),
        block_columns=block_columns,
        num_warps=8,
        num_stages=1,
        launch_pdl=launch_pdl,
    )
    return matrix


__all__ = ["normalize_columns_"]
