from __future__ import annotations

import torch
import triton
import triton.language as tl


_N = 32


@triton.jit
def _polar32_kernel(
    matrix,
    matrix_buffers,
    vector_buffers,
    polar,
    batch_size,
    n: tl.constexpr,
    num_sweeps: tl.constexpr,
    rotation_eps: tl.constexpr,
):
    batch = tl.program_id(0)
    axis = tl.arange(0, n)
    rows = axis[:, None]
    cols = axis[None, :]
    offsets = rows * n + cols
    matrix_base = batch * n * n
    slot_stride = batch_size * n * n
    values = tl.load(matrix + matrix_base + offsets).to(tl.float32)
    tl.store(matrix_buffers + matrix_base + offsets, values)
    tl.store(vector_buffers + matrix_base + offsets, tl.where(rows == cols, 1.0, 0.0))
    tl.debug_barrier()

    for sweep in tl.range(0, num_sweeps):
        for round_id in tl.range(0, n - 1):
            iteration = sweep * (n - 1) + round_id
            source_slot = iteration % 2
            target_slot = 1 - source_slot
            source_base = source_slot * slot_stride + matrix_base
            target_base = target_slot * slot_stride + matrix_base
            partner = tl.where(
                axis == n - 1,
                round_id,
                tl.where(axis == round_id, n - 1, (2 * round_id - axis + n - 1) % (n - 1)),
            )

            current = tl.load(matrix_buffers + source_base + offsets)
            paired = tl.load(matrix_buffers + source_base + rows * n + partner[None, :])
            norm_current = tl.sum(current * current, axis=0)
            norm_paired = tl.sum(paired * paired, axis=0)
            cross = tl.sum(current * paired, axis=0)
            lo = tl.minimum(axis, partner)
            norm_lo = tl.where(axis == lo, norm_current, norm_paired)
            norm_hi = tl.where(axis == lo, norm_paired, norm_current)
            active = tl.abs(cross) > rotation_eps * tl.sqrt(norm_lo * norm_hi)
            tau = (norm_hi - norm_lo) / (2.0 * cross)
            sign = tl.where(tau >= 0.0, 1.0, -1.0)
            tangent = sign / (tl.abs(tau) + tl.sqrt(1.0 + tau * tau))
            tangent = tl.where(active, tangent, 0.0)
            cosine = tl.rsqrt(1.0 + tangent * tangent)
            sine = tangent * cosine
            partner_coeff = tl.where(axis == lo, -sine, sine)

            updated = current * cosine[None, :] + paired * partner_coeff[None, :]
            vectors = tl.load(vector_buffers + source_base + offsets)
            paired_vectors = tl.load(vector_buffers + source_base + rows * n + partner[None, :])
            updated_vectors = (
                vectors * cosine[None, :] + paired_vectors * partner_coeff[None, :]
            )
            tl.store(matrix_buffers + target_base + offsets, updated)
            tl.store(vector_buffers + target_base + offsets, updated_vectors)
            tl.debug_barrier()

    final_slot: tl.constexpr = (num_sweeps * (n - 1)) % 2
    final_base = final_slot * slot_stride + matrix_base
    diagonalized = tl.load(matrix_buffers + final_base + offsets)
    vectors = tl.load(vector_buffers + final_base + offsets)
    sigma = tl.sqrt(tl.sum(diagonalized * diagonalized, axis=0))
    floor = tl.max(sigma, axis=0) * 1.0e-7
    left_vectors = diagonalized / tl.maximum(sigma[None, :], floor)
    result = tl.dot(vectors, tl.trans(left_vectors), input_precision="tf32x3")
    tl.store(polar + matrix_base + offsets, result)


def polar_orthogonal_32(matrix: torch.Tensor, *, num_sweeps: int = 8) -> torch.Tensor:
    """Return the orthogonal polar factor transpose ``V @ U.T`` for 32x32 inputs."""
    if matrix.ndim != 3 or matrix.shape[-2:] != (_N, _N):
        raise ValueError("matrix must have shape (batch, 32, 32)")
    if matrix.dtype != torch.float32 or not matrix.is_cuda:
        raise ValueError("matrix must be a CUDA torch.float32 tensor")
    if not matrix.is_contiguous():
        matrix = matrix.contiguous()
    batch = matrix.shape[0]
    matrix_buffers = torch.empty((2, batch, _N, _N), device=matrix.device, dtype=torch.float32)
    vector_buffers = torch.empty_like(matrix_buffers)
    polar = torch.empty_like(matrix)
    _polar32_kernel[(batch,)](
        matrix,
        matrix_buffers,
        vector_buffers,
        polar,
        batch,
        n=_N,
        num_sweeps=num_sweeps,
        rotation_eps=1.0e-7,
        num_warps=8,
        num_stages=1,
    )
    return polar
