from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _correction256_kernel(
    inverse,
    current,
    correction,
    n: tl.constexpr,
    block: tl.constexpr,
    block_k: tl.constexpr,
):
    batch = tl.program_id(0)
    tile_m = tl.program_id(1)
    tile_n = tl.program_id(2)
    rows = tile_m * block + tl.arange(0, block)
    cols = tile_n * block + tl.arange(0, block)
    accumulator = tl.zeros((block, block), dtype=tl.float32)
    for start in tl.range(0, n, block_k):
        inner = start + tl.arange(0, block_k)
        left = tl.load(
            inverse + batch * n * n + rows[:, None] * n + inner[None, :]
        )
        right = tl.load(
            current + batch * n * n + inner[:, None] * n + cols[None, :]
        )
        accumulator += tl.dot(left.to(tl.float16), right.to(tl.float16))
    result = -0.5 * accumulator + tl.where(rows[:, None] == cols[None, :], 1.5, 0.0)
    tl.store(
        correction + batch * n * n + rows[:, None] * n + cols[None, :],
        result,
    )


@triton.jit
def _dual_product256_kernel(
    current,
    inverse,
    correction,
    current_out,
    inverse_out,
    n: tl.constexpr,
    block: tl.constexpr,
    block_k: tl.constexpr,
):
    combined_batch = tl.program_id(0)
    which = combined_batch & 1
    batch = combined_batch >> 1
    tile_m = tl.program_id(1)
    tile_n = tl.program_id(2)
    rows = tile_m * block + tl.arange(0, block)
    cols = tile_n * block + tl.arange(0, block)
    accumulator = tl.zeros((block, block), dtype=tl.float32)
    matrix_stride = n * n
    left_matrix = tl.where(which == 0, current, correction)
    right_matrix = tl.where(which == 0, correction, inverse)
    output = tl.where(which == 0, current_out, inverse_out)

    for start in tl.range(0, n, block_k):
        inner = start + tl.arange(0, block_k)
        left_offsets = batch * matrix_stride + rows[:, None] * n + inner[None, :]
        right_offsets = batch * matrix_stride + inner[:, None] * n + cols[None, :]
        left = tl.load(left_matrix + left_offsets)
        right = tl.load(right_matrix + right_offsets)
        accumulator += tl.dot(left.to(tl.float16), right.to(tl.float16))

    tl.store(
        output + batch * matrix_stride + rows[:, None] * n + cols[None, :],
        accumulator,
    )


def coupled_inverse_sqrt_256(
    current: torch.Tensor,
    inverse: torch.Tensor,
    *,
    iterations: int = 10,
) -> torch.Tensor:
    """Run the coupled Newton--Schulz inverse-square-root iteration.

    ``current`` must be the normalized 256x256 Gram matrix and ``inverse``
    the matching identity batch.  The returned tensor is the inverse square
    root of the normalized Gram matrix.
    """
    if current.ndim != 3 or current.shape[-2:] != (256, 256):
        raise ValueError("current must have shape (batch, 256, 256)")
    if inverse.shape != current.shape:
        raise ValueError("inverse must match current")
    if any(t.dtype != torch.float32 or not t.is_cuda for t in (current, inverse)):
        raise ValueError("inputs must be CUDA torch.float32 tensors")

    batch = current.shape[0]
    current_a = current.contiguous()
    inverse_a = inverse.contiguous()
    current_b = torch.empty_like(current_a)
    inverse_b = torch.empty_like(inverse_a)
    correction = torch.empty_like(current_a)
    block = 128
    grid = (batch, triton.cdiv(256, block), triton.cdiv(256, block))
    dual_grid = (2 * batch, triton.cdiv(256, block), triton.cdiv(256, block))
    for _ in range(iterations):
        _correction256_kernel[grid](
            inverse_a,
            current_a,
            correction,
            n=256,
            block=block,
            block_k=32,
            num_warps=8,
            num_stages=3,
        )
        _dual_product256_kernel[dual_grid](
            current_a,
            inverse_a,
            correction,
            current_b,
            inverse_b,
            n=256,
            block=block,
            block_k=32,
            num_warps=8,
            num_stages=3,
        )
        current_a, current_b = current_b, current_a
        inverse_a, inverse_b = inverse_b, inverse_a
    return inverse_a


@torch.no_grad()
def polar_orthonormalize_256(
    matrix: torch.Tensor,
    *,
    iterations: int = 10,
) -> torch.Tensor:
    """Triton-control prototype for a tall ``(*, m, 256)`` polar factor."""
    if matrix.ndim != 3 or matrix.shape[-1] != 256:
        raise ValueError("matrix must have shape (batch, m, 256)")
    gram = matrix.mT @ matrix
    scale = gram.abs().sum(dim=-1).amax(dim=-1).clamp_min(1e-20)
    current = gram / scale[:, None, None]
    inverse = torch.eye(256, device=matrix.device).expand(matrix.shape[0], -1, -1).clone()
    inverse = coupled_inverse_sqrt_256(current, inverse, iterations=iterations)
    inverse = inverse / scale.sqrt()[:, None, None]
    return matrix @ inverse
