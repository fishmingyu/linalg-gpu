from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.language.extra import cuda as tl_cuda


@triton.jit
def _row_energy_kernel(
    matrix,
    row_energy,
    n: tl.constexpr,
    block_n: tl.constexpr,
):
    program = tl.program_id(0)
    column = tl.arange(0, block_n)
    mask = column < n
    value = tl.load(
        matrix + program * n + column, mask=mask, other=0.0
    ).to(tl.float32)
    tl.store(row_energy + program, tl.sum(value * value, axis=0))
    tl_cuda.gdc_launch_dependents()


@triton.jit
def _matrix_stats_kernel(
    matrix,
    row_energy,
    stats,
    n: tl.constexpr,
    block_n: tl.constexpr,
):
    batch = tl.program_id(0)
    axis = tl.arange(0, block_n)
    mask = axis < n
    tl_cuda.gdc_wait()
    energy = tl.load(
        row_energy + batch * n + axis, mask=mask, other=0.0
    ).to(tl.float32)
    diagonal = tl.load(
        matrix + batch * n * n + axis * n + axis,
        mask=mask,
        other=0.0,
    ).to(tl.float32)
    frobenius_squared = tl.sum(energy, axis=0)
    trace = tl.sum(diagonal, axis=0)
    maximum = tl.max(tl.where(mask, energy, -float("inf")), axis=0)
    minimum = tl.min(tl.where(mask, energy, float("inf")), axis=0)
    safe_frobenius = tl.maximum(frobenius_squared, 1.0e-30)
    safe_minimum = tl.maximum(minimum, 1.0e-30)
    base = batch * 5
    tl.store(stats + base + 0, trace)
    tl.store(stats + base + 1, safe_frobenius)
    tl.store(stats + base + 2, maximum / safe_minimum)
    tl.store(stats + base + 3, trace * trace / safe_frobenius)
    tl.store(stats + base + 4, trace * tl.rsqrt(safe_frobenius))
    tl_cuda.gdc_launch_dependents()


def matrix_stats(data: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """Return trace, Frobenius², row spread, effective rank, positive ratio."""
    if data.ndim != 3 or data.shape[-1] != data.shape[-2]:
        raise ValueError("data must be a batched square matrix")
    if data.dtype is not torch.float32 or not data.is_cuda or not data.is_contiguous():
        raise ValueError("data must be contiguous CUDA FP32")
    batch, n, _ = data.shape
    if n not in (512, 1024):
        raise ValueError("matrix_stats supports n=512 or n=1024")
    row_energy = torch.empty((batch, n), device=data.device, dtype=torch.float32)
    stats = torch.empty((batch, 5), device=data.device, dtype=torch.float32)
    block_n = triton.next_power_of_2(n)
    use_pdl = torch.cuda.get_device_capability()[0] >= 9
    _row_energy_kernel[(batch * n,)](
        data,
        row_energy,
        n=n,
        block_n=block_n,
        num_warps=8,
        num_stages=1,
    )
    _matrix_stats_kernel[(batch,)](
        data,
        row_energy,
        stats,
        n=n,
        block_n=block_n,
        num_warps=8,
        num_stages=1,
        launch_pdl=use_pdl,
    )
    return tuple(stats[:, index] for index in range(5))


__all__ = ["matrix_stats"]
