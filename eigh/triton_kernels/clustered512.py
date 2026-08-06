from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _clustered_projector_seeds_kernel(
    matrix,
    low,
    high,
    n: tl.constexpr,
    rank: tl.constexpr,
    block: tl.constexpr,
):
    offsets = tl.program_id(0) * block + tl.arange(0, block)
    total = tl.num_programs(0) * block
    # The launch grid is exact for n=512 and block=256; retain an explicit
    # matrix count derived from the flattened launch for simple pointer math.
    matrix_index = offsets // (n * n)
    element = offsets - matrix_index * n * n
    row = element // n
    column = element - row * n
    value = tl.load(matrix + offsets)
    diagonal = row == column
    is_low = column < rank
    low_column = column
    high_column = column - rank
    low_value = 0.5 * (tl.where(diagonal, 1.0, 0.0) - value)
    high_value = 0.5 * (tl.where(diagonal, 1.0, 0.0) + value)
    tl.store(
        low + matrix_index * n * rank + row * rank + low_column,
        low_value,
        mask=is_low,
    )
    tl.store(
        high + matrix_index * n * (n - rank) + row * (n - rank) + high_column,
        high_value,
        mask=~is_low,
    )


def clustered_projector_seeds_512(
    matrix: torch.Tensor,
    *,
    rank: int = 170,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build contiguous bases from ``(I-A)/2`` and ``(I+A)/2`` directly."""
    if matrix.ndim != 3 or matrix.shape[-2:] != (512, 512):
        raise ValueError("matrix must have shape (batch, 512, 512)")
    if matrix.dtype != torch.float32 or not matrix.is_cuda or not matrix.is_contiguous():
        raise ValueError("matrix must be contiguous CUDA torch.float32")
    if not 0 < rank < 512:
        raise ValueError("rank must be between 1 and 511")
    batch = matrix.shape[0]
    low = torch.empty((batch, 512, rank), device=matrix.device, dtype=torch.float32)
    high = torch.empty(
        (batch, 512, 512 - rank),
        device=matrix.device,
        dtype=torch.float32,
    )
    block = 256
    grid = (triton.cdiv(matrix.numel(), block),)
    _clustered_projector_seeds_kernel[grid](
        matrix,
        low,
        high,
        n=512,
        rank=rank,
        block=block,
        num_warps=8,
    )
    return low, high
