from __future__ import annotations

import torch
import triton
import triton.language as tl


_N = 32
_MATRIX_ELEMENTS = _N * _N


@triton.jit
def _jacobi32_kernel(
    data,
    matrix_buffers,
    vector_buffers,
    values,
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

    matrix = tl.load(data + matrix_base + offsets).to(tl.float32)
    scale = tl.max(tl.max(tl.abs(matrix), axis=1), axis=0)
    scale = tl.where(scale > 0.0, scale, 1.0)
    matrix = matrix / scale

    tl.store(matrix_buffers + matrix_base + offsets, matrix)
    tl.store(vector_buffers + matrix_base + offsets, tl.where(rows == cols, 1.0, 0.0))
    tl.debug_barrier()

    # A round-robin schedule covers every unordered pair in N - 1 rounds.
    # The last index is fixed. In round r it is paired with r; all remaining
    # indices i are paired with (2*r - i) mod (N - 1).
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

            lo = tl.minimum(axis, partner)
            hi = tl.maximum(axis, partner)
            app = tl.load(matrix_buffers + source_base + lo * n + lo)
            aqq = tl.load(matrix_buffers + source_base + hi * n + hi)
            apq = tl.load(matrix_buffers + source_base + lo * n + hi)

            active = tl.abs(apq) > rotation_eps
            tau = (aqq - app) / (2.0 * apq)
            sign = tl.where(tau >= 0.0, 1.0, -1.0)
            tangent = sign / (tl.abs(tau) + tl.sqrt(1.0 + tau * tau))
            tangent = tl.where(active, tangent, 0.0)
            cosine = tl.rsqrt(1.0 + tangent * tangent)
            sine = tangent * cosine
            partner_coeff = tl.where(axis == lo, -sine, sine)

            row_partner = partner[:, None]
            col_partner = partner[None, :]
            row_c = cosine[:, None]
            col_c = cosine[None, :]
            row_partner_coeff = partner_coeff[:, None]
            col_partner_coeff = partner_coeff[None, :]

            a_rc = tl.load(matrix_buffers + source_base + rows * n + cols)
            a_pc = tl.load(matrix_buffers + source_base + row_partner * n + cols)
            a_rp = tl.load(matrix_buffers + source_base + rows * n + col_partner)
            a_pp = tl.load(matrix_buffers + source_base + row_partner * n + col_partner)
            updated = (
                row_c * col_c * a_rc
                + row_partner_coeff * col_c * a_pc
                + row_c * col_partner_coeff * a_rp
                + row_partner_coeff * col_partner_coeff * a_pp
            )

            q_rc = tl.load(vector_buffers + source_base + rows * n + cols)
            q_rp = tl.load(vector_buffers + source_base + rows * n + col_partner)
            updated_q = col_c * q_rc + col_partner_coeff * q_rp

            tl.store(matrix_buffers + target_base + offsets, updated)
            tl.store(vector_buffers + target_base + offsets, updated_q)
            tl.debug_barrier()

    final_slot: tl.constexpr = (num_sweeps * (n - 1)) % 2
    final_base = final_slot * slot_stride + matrix_base
    diagonal = tl.load(matrix_buffers + final_base + axis * n + axis)
    tl.store(values + batch * n + axis, diagonal * scale)


def jacobi_diagonalize_32(
    data: torch.Tensor,
    *,
    num_sweeps: int = 6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return unsorted Jacobi vectors and diagonal values for 32x32 matrices."""
    if data.ndim != 3 or data.shape[-2:] != (_N, _N):
        raise ValueError(f"jacobi_eigh_32 expects (batch, 32, 32), got {tuple(data.shape)}")
    if data.dtype != torch.float32 or not data.is_cuda:
        raise ValueError("jacobi_eigh_32 expects a CUDA torch.float32 tensor")

    batch = data.shape[0]
    matrix_buffers = torch.empty((2, batch, _N, _N), device=data.device, dtype=torch.float32)
    vector_buffers = torch.empty_like(matrix_buffers)
    values = torch.empty((batch, _N), device=data.device, dtype=torch.float32)
    _jacobi32_kernel[(batch,)](
        data,
        matrix_buffers,
        vector_buffers,
        values,
        batch,
        n=_N,
        num_sweeps=num_sweeps,
        rotation_eps=1.0e-7,
        num_warps=8,
        num_stages=1,
    )

    final_slot = (num_sweeps * (_N - 1)) % 2
    vectors = vector_buffers[final_slot]
    return vectors, values


def jacobi_eigh_32(data: torch.Tensor, *, num_sweeps: int = 6) -> tuple[torch.Tensor, torch.Tensor]:
    """Approximate sorted eigendecomposition for 32x32 symmetric matrices."""
    vectors, values = jacobi_diagonalize_32(data, num_sweeps=num_sweeps)
    values, permutation = values.sort(dim=-1)
    vectors = torch.gather(vectors, 2, permutation[:, None, :].expand(-1, _N, -1))
    return vectors, values.contiguous()
