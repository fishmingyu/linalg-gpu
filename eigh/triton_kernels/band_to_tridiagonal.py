from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _band_to_tridiagonal_kernel(
    matrix,
    reflectors,
    n: tl.constexpr,
    half_band: tl.constexpr,
    storage_band: tl.constexpr,
    segment_rows: tl.constexpr,
    num_segments: tl.constexpr,
    max_chases: tl.constexpr,
):
    """Chase rank-1 Householder bulges through a symmetric band matrix.

    One program owns one matrix, which makes all transformations ordered and
    avoids inter-program synchronization.  A reflector has at most
    ``half_band`` entries.  Its matrix product is supported on at most three
    adjacent band blocks, so each step only reads and writes a narrow strip.
    """
    batch = tl.program_id(0)
    matrix_base = batch * n * n
    reflector_batch_base = batch * n * max_chases * storage_band
    band_axis = tl.arange(0, storage_band)
    row_axis = tl.arange(0, segment_rows)

    for column in tl.range(0, n - 2):
        for chase in tl.range(0, max_chases):
            support_start = column + 1 + chase * half_band
            is_active = support_start < n - 1
            support_rows = support_start + band_axis
            support_mask = (
                is_active
                & (band_axis < half_band)
                & (support_rows < n)
            )

            # The first reflector eliminates the original band entries in
            # column.  Later reflectors eliminate the bulge created one band
            # block earlier.
            target_column = tl.where(chase == 0, column, support_start - half_band)
            x = tl.load(
                matrix + matrix_base + support_rows * n + target_column,
                mask=support_mask,
                other=0.0,
            ).to(tl.float32)
            norm = tl.sqrt(tl.sum(x * x, axis=0))
            first = tl.sum(tl.where(band_axis == 0, x, 0.0), axis=0)
            alpha = -tl.where(first >= 0.0, norm, -norm)
            vector = tl.where(band_axis == 0, x - alpha, x)
            vector_norm = tl.sqrt(tl.sum(vector * vector, axis=0))
            unit = tl.where(
                support_mask & (vector_norm > 1.0e-20),
                vector / vector_norm,
                0.0,
            )

            reflector_base = (
                reflector_batch_base
                + (column * max_chases + chase) * storage_band
            )
            tl.store(
                reflectors + reflector_base + band_axis,
                unit,
                mask=band_axis < storage_band,
            )
            tl.debug_barrier()

            # The scalar projection only depends on support x support.  Keep
            # this 64x64 square live, then stream the larger affected strip in
            # three 64-row segments to avoid register spills.
            support_square = tl.load(
                matrix
                + matrix_base
                + support_rows[:, None] * n
                + support_rows[None, :],
                mask=support_mask[:, None] & support_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            support_product = tl.sum(support_square * unit[None, :], axis=1)
            projection = tl.sum(unit * support_product, axis=0)
            companion_support = 2.0 * (support_product - unit * projection)
            product_end = tl.minimum(support_start + 2 * half_band, n)
            support_offset = support_start - target_column

            for segment in tl.range(0, num_segments):
                segment_axis = segment * segment_rows + row_axis
                global_rows = target_column + segment_axis
                row_mask = is_active & (global_rows < product_end)
                strip = tl.load(
                    matrix
                    + matrix_base
                    + global_rows[:, None] * n
                    + support_rows[None, :],
                    mask=row_mask[:, None] & support_mask[None, :],
                    other=0.0,
                ).to(tl.float32)
                product = tl.sum(strip * unit[None, :], axis=1)
                padded_unit = tl.load(
                    reflectors
                    + reflector_base
                    + (segment_axis - support_offset),
                    mask=(segment_axis >= support_offset)
                    & (segment_axis < support_offset + half_band)
                    & row_mask,
                    other=0.0,
                ).to(tl.float32)
                companion = 2.0 * (product - padded_unit * projection)
                updated = (
                    strip
                    - companion[:, None] * unit[None, :]
                    - padded_unit[:, None] * companion_support[None, :]
                )
                tl.debug_barrier()
                tl.store(
                    matrix
                    + matrix_base
                    + global_rows[:, None] * n
                    + support_rows[None, :],
                    updated,
                    mask=row_mask[:, None] & support_mask[None, :],
                )

                # Mirror only the part outside support x support; the square
                # was already stored above.  This avoids overlapping stores.
                outside_support = (global_rows < support_start) | (
                    global_rows >= support_start + half_band
                )
                tl.store(
                    matrix
                    + matrix_base
                    + support_rows[:, None] * n
                    + global_rows[None, :],
                    tl.trans(updated),
                    mask=support_mask[:, None]
                    & row_mask[None, :]
                    & outside_support[None, :],
                )
                tl.debug_barrier()


def band_to_tridiagonal_512(
    matrix: torch.Tensor,
    *,
    half_band: int = 63,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reduce a symmetric half-bandwidth-63 matrix to tridiagonal form.

    The returned reflector layout is ``(batch, column, chase, 64)``.  For a
    reflector at ``(column, chase)``, its first entry belongs to row
    ``column + 1 + chase * half_band``.
    """
    if matrix.ndim != 3 or matrix.shape[-2:] != (512, 512):
        raise ValueError("matrix must have shape (batch, 512, 512)")
    if matrix.dtype != torch.float32 or not matrix.is_cuda:
        raise ValueError("matrix must be a CUDA torch.float32 tensor")
    if half_band != 63:
        raise ValueError("the first prototype requires half_band=63")

    max_chases = triton.cdiv(511, half_band)
    reduced = matrix.clone()
    reflectors = torch.zeros(
        (matrix.shape[0], 512, max_chases, 64),
        device=matrix.device,
        dtype=torch.float32,
    )
    _band_to_tridiagonal_kernel[(matrix.shape[0],)](
        reduced,
        reflectors,
        n=512,
        half_band=half_band,
        storage_band=64,
        segment_rows=64,
        num_segments=3,
        max_chases=max_chases,
        num_warps=16,
        num_stages=1,
    )
    return reduced, reflectors
