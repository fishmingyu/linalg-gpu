from __future__ import annotations

import torch

from triton_kernels.symmetric_update import matrix_panel_product, symmetric_rank2k_update


_BLOCK = 32


def _psd_invsqrt(matrix: torch.Tensor, relative_floor: float = 1.0e-7) -> torch.Tensor:
    values, vectors = torch.linalg.eigh(matrix)
    floor = values.abs().amax(dim=-1, keepdim=True) * relative_floor
    inverse = values.clamp_min(floor).rsqrt()
    return torch.bmm(vectors * inverse[:, None, :], vectors.mT)


def block_reflector_panel_512(
    matrix: torch.Tensor,
    panel_start: int = 0,
    *,
    precision: str = "tf32x3",
    in_place: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reduce one 32-column panel with a rank-32 orthogonal reflector.

    The high-throughput matrix-panel and symmetric rank-2k operations are
    Triton kernels. The 32x32 control-plane decompositions are intentionally
    kept explicit here so they can be replaced independently.
    """
    if matrix.ndim != 3 or matrix.shape[-2:] != (512, 512):
        raise ValueError("matrix must have shape (batch, 512, 512)")
    if matrix.dtype != torch.float32 or not matrix.is_cuda:
        raise ValueError("matrix must be a CUDA torch.float32 tensor")
    if panel_start < 0 or panel_start + 2 * _BLOCK > 512:
        raise ValueError("panel_start does not leave two complete 32-row blocks")
    if panel_start % _BLOCK:
        raise ValueError("panel_start must be a multiple of 32")

    batch = matrix.shape[0]
    active_start = panel_start + _BLOCK
    panel = matrix[:, active_start:, panel_start : panel_start + _BLOCK].contiguous()

    # Polar orthogonalization of the tall panel: panel = basis @ R.
    basis = torch.bmm(panel, _psd_invsqrt(torch.bmm(panel.mT, panel)))

    # Rotate the basis so its overlap with the target coordinate block is
    # symmetric. This makes a single block Householder reflector map the basis
    # onto the target block.
    overlap = basis[:, :_BLOCK, :].contiguous()
    left_vectors, _, right_vectors_h = torch.linalg.svd(overlap, full_matrices=False)
    orientation = torch.bmm(right_vectors_h.mT, left_vectors.mT)
    aligned_basis = torch.bmm(basis, orientation)

    target = torch.zeros_like(aligned_basis)
    target[:, :_BLOCK, :] = torch.eye(_BLOCK, device=matrix.device, dtype=torch.float32)
    difference = aligned_basis - target
    active_reflector = torch.bmm(
        difference,
        _psd_invsqrt(torch.bmm(difference.mT, difference)),
    )
    reflector = torch.zeros((batch, 512, _BLOCK), device=matrix.device, dtype=torch.float32)
    reflector[:, active_start:, :] = active_reflector

    # H A H = A - U W.T - W U.T for H = I - 2 U U.T and
    # W = 2 * (A U - U (U.T A U)).
    matrix_times_reflector = matrix_panel_product(
        matrix,
        reflector,
        precision=precision,
        start_k=active_start,
    )
    projected = torch.bmm(reflector.mT, matrix_times_reflector)
    companion = 2.0 * (
        matrix_times_reflector - torch.bmm(reflector, projected)
    )
    reduced = symmetric_rank2k_update(
        matrix,
        reflector,
        companion,
        precision=precision,
        out=matrix if in_place else None,
        active_start=active_start,
    )
    return reduced, reflector


def dense_to_block_tridiagonal_512(
    matrix: torch.Tensor,
    *,
    precision: str = "fp16",
) -> tuple[torch.Tensor, list[torch.Tensor]]:
    """Reduce dense 512x512 batches to 32x32 block-tridiagonal form."""
    reduced = matrix.clone()
    reflectors: list[torch.Tensor] = []
    for panel_start in range(0, 448, _BLOCK):
        reduced, reflector = block_reflector_panel_512(
            reduced,
            panel_start,
            precision=precision,
            in_place=True,
        )
        reflectors.append(reflector)
    return reduced, reflectors
