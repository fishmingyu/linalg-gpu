from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _matrix_panel_product_kernel(
    matrix,
    panel,
    output,
    n,
    start_k,
    rank: tl.constexpr,
    block_rank: tl.constexpr,
    block_m: tl.constexpr,
    block_k: tl.constexpr,
    use_fp16: tl.constexpr,
    use_tf32x3: tl.constexpr,
):
    batch = tl.program_id(0)
    tile_m = tl.program_id(1)
    rows = tile_m * block_m + tl.arange(0, block_m)
    cols = tl.arange(0, block_rank)
    accumulator = tl.zeros((block_m, block_rank), dtype=tl.float32)

    for current_k in tl.range(start_k, n, block_k):
        inner = current_k + tl.arange(0, block_k)
        matrix_tile = tl.load(
            matrix + batch * n * n + rows[:, None] * n + inner[None, :],
            mask=(rows[:, None] < n) & (inner[None, :] < n),
            other=0.0,
        ).to(tl.float32)
        panel_tile = tl.load(
            panel + batch * n * rank + inner[:, None] * rank + cols[None, :],
            mask=(inner[:, None] < n) & (cols[None, :] < rank),
            other=0.0,
        ).to(tl.float32)
        if use_fp16:
            accumulator += tl.dot(matrix_tile.to(tl.float16), panel_tile.to(tl.float16))
        elif use_tf32x3:
            accumulator += tl.dot(matrix_tile, panel_tile, input_precision="tf32x3")
        else:
            accumulator += tl.dot(matrix_tile, panel_tile, input_precision="tf32")

    tl.store(
        output + batch * n * rank + rows[:, None] * rank + cols[None, :],
        accumulator,
        mask=(rows[:, None] < n) & (cols[None, :] < rank),
    )


@triton.jit
def _symmetric_rank2k_kernel(
    matrix,
    left,
    right,
    output,
    n,
    active_start,
    rank: tl.constexpr,
    block_rank: tl.constexpr,
    block_m: tl.constexpr,
    block_n: tl.constexpr,
    use_fp16: tl.constexpr,
    use_tf32x3: tl.constexpr,
    in_place: tl.constexpr,
):
    batch = tl.program_id(0)
    tile_m = tl.program_id(1)
    tile_n = tl.program_id(2)
    rows = tile_m * block_m + tl.arange(0, block_m)
    cols = tile_n * block_n + tl.arange(0, block_n)
    inner = tl.arange(0, block_rank)
    row_mask = rows < n
    col_mask = cols < n

    matrix_tile = tl.load(
        matrix + batch * n * n + rows[:, None] * n + cols[None, :],
        mask=row_mask[:, None] & col_mask[None, :],
        other=0.0,
    ).to(tl.float32)
    left_rows = tl.load(
        left + batch * n * rank + rows[:, None] * rank + inner[None, :],
        mask=row_mask[:, None] & (inner[None, :] < rank),
        other=0.0,
    ).to(tl.float32)
    right_rows = tl.load(
        right + batch * n * rank + rows[:, None] * rank + inner[None, :],
        mask=row_mask[:, None] & (inner[None, :] < rank),
        other=0.0,
    ).to(tl.float32)
    left_cols = tl.load(
        left + batch * n * rank + cols[:, None] * rank + inner[None, :],
        mask=col_mask[:, None] & (inner[None, :] < rank),
        other=0.0,
    ).to(tl.float32)
    right_cols = tl.load(
        right + batch * n * rank + cols[:, None] * rank + inner[None, :],
        mask=col_mask[:, None] & (inner[None, :] < rank),
        other=0.0,
    ).to(tl.float32)

    if (tile_m + 1) * block_m <= active_start and (tile_n + 1) * block_n <= active_start:
        if not in_place:
            tl.store(
                output + batch * n * n + rows[:, None] * n + cols[None, :],
                matrix_tile,
                mask=row_mask[:, None] & col_mask[None, :],
            )
    else:
        if use_fp16:
            update_lr = tl.dot(left_rows.to(tl.float16), tl.trans(right_cols.to(tl.float16)))
            update_rl = tl.dot(right_rows.to(tl.float16), tl.trans(left_cols.to(tl.float16)))
        elif use_tf32x3:
            update_lr = tl.dot(left_rows, tl.trans(right_cols), input_precision="tf32x3")
            update_rl = tl.dot(right_rows, tl.trans(left_cols), input_precision="tf32x3")
        else:
            update_lr = tl.dot(left_rows, tl.trans(right_cols), input_precision="tf32")
            update_rl = tl.dot(right_rows, tl.trans(left_cols), input_precision="tf32")
        result = matrix_tile - update_lr - update_rl
        tl.store(
            output + batch * n * n + rows[:, None] * n + cols[None, :],
            result,
            mask=row_mask[:, None] & col_mask[None, :],
        )


def symmetric_rank2k_update(
    matrix: torch.Tensor,
    left: torch.Tensor,
    right: torch.Tensor,
    *,
    precision: str = "fp16",
    out: torch.Tensor | None = None,
    active_start: int = 0,
) -> torch.Tensor:
    """Compute ``A - V W.T - W V.T`` with FP32 output."""
    if matrix.ndim != 3 or matrix.shape[-1] != matrix.shape[-2]:
        raise ValueError("matrix must have shape (batch, n, n)")
    if left.ndim != 3 or right.shape != left.shape:
        raise ValueError("left and right must have the same (batch, n, rank) shape")
    batch, n, _ = matrix.shape
    if left.shape[:2] != (batch, n):
        raise ValueError("left/right leading dimensions must match matrix")
    rank = left.shape[-1]
    if rank not in (32, 64, 96, 128):
        raise ValueError("rank must be one of 32, 64, 96, or 128")
    if any(t.dtype != torch.float32 or not t.is_cuda for t in (matrix, left, right)):
        raise ValueError("all inputs must be CUDA torch.float32 tensors")
    if precision not in {"fp16", "tf32", "tf32x3"}:
        raise ValueError("precision must be one of: fp16, tf32, tf32x3")
    if not 0 <= active_start <= n or active_start % 32:
        raise ValueError("active_start must be a multiple of 32 in [0, n]")
    if out is None:
        out = torch.empty_like(matrix)
    elif out.shape != matrix.shape or out.dtype != torch.float32 or not out.is_cuda:
        raise ValueError("out must match matrix shape, dtype, and device")

    block_m = 64
    block_n = 64
    grid = (batch, triton.cdiv(n, block_m), triton.cdiv(n, block_n))
    _symmetric_rank2k_kernel[grid](
        matrix,
        left,
        right,
        out,
        n,
        active_start,
        rank=rank,
        block_rank=triton.next_power_of_2(rank),
        block_m=block_m,
        block_n=block_n,
        use_fp16=precision == "fp16",
        use_tf32x3=precision == "tf32x3",
        in_place=out.data_ptr() == matrix.data_ptr(),
        num_warps=8,
        num_stages=2,
    )
    return out


def matrix_panel_product(
    matrix: torch.Tensor,
    panel: torch.Tensor,
    *,
    precision: str = "fp16",
    out: torch.Tensor | None = None,
    start_k: int = 0,
) -> torch.Tensor:
    """Compute a batched square-matrix by rank-32 panel product."""
    if matrix.ndim != 3 or matrix.shape[-1] != matrix.shape[-2]:
        raise ValueError("matrix must have shape (batch, n, n)")
    batch, n, _ = matrix.shape
    if panel.ndim != 3 or panel.shape[:2] != (batch, n):
        raise ValueError("panel leading dimensions must match the matrix")
    rank = panel.shape[-1]
    if rank not in (32, 64, 96, 128):
        raise ValueError("panel rank must be one of 32, 64, 96, or 128")
    if any(t.dtype != torch.float32 or not t.is_cuda for t in (matrix, panel)):
        raise ValueError("all inputs must be CUDA torch.float32 tensors")
    if precision not in {"fp16", "tf32", "tf32x3"}:
        raise ValueError("precision must be one of: fp16, tf32, tf32x3")
    if not 0 <= start_k < n or start_k % 32:
        raise ValueError("start_k must be a multiple of 32 in [0, n)")
    if out is None:
        out = torch.empty_like(panel)
    elif out.shape != panel.shape or out.dtype != torch.float32 or not out.is_cuda:
        raise ValueError("out must match panel shape, dtype, and device")

    block_m = 64
    block_k = 64
    _matrix_panel_product_kernel[(batch, triton.cdiv(n, block_m))](
        matrix,
        panel,
        out,
        n,
        start_k,
        rank=rank,
        block_rank=triton.next_power_of_2(rank),
        block_m=block_m,
        block_k=block_k,
        use_fp16=precision == "fp16",
        use_tf32x3=precision == "tf32x3",
        num_warps=8,
        num_stages=3,
    )
    return out
