"""Magnitude-split n352 leaf for the signed LAPACK geometric route."""

from __future__ import annotations

import math

import torch

import submission as sub


@torch.no_grad()
def magnitude_split_n352(
    data: torch.Tensor,
    *,
    sign_iterations: int = 7,
    leverage_seed: bool = False,
):
    batch, n, _ = data.shape
    assert n == 352
    rank = n // 2
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("high")
    try:
        eye = torch.eye(n, device=data.device).expand(batch, -1, -1)
        squared = data @ data

        # The routed n1024 LAPACK-geometric spectrum has ratio
        # ulp**(1/1023).  The outer A^4 range retains the leading 352
        # magnitudes.  Recover their leading scale from the Frobenius norm,
        # then split between magnitude indices 175 and 176.
        ratio = (2.0 * torch.finfo(torch.float32).eps) ** (1.0 / 1023.0)
        squared_ratio = ratio * ratio
        geometric_energy = (
            (1.0 - squared_ratio**n) / (1.0 - squared_ratio)
        )
        leading = data.square().sum(dim=(-2, -1)).sqrt() / math.sqrt(
            geometric_energy
        )
        threshold = leading * ratio ** (rank - 0.5)
        center = threshold.square()
        upper = (1.05 * leading).square()
        radius = torch.maximum(center, upper - center).clamp_min(1.0e-20) * 1.2

        sign = (
            (squared - center[:, None, None] * eye)
            / radius[:, None, None]
        ).to(torch.float16)
        sign = sub._e202_n352_symmetric_sign(sign, sign_iterations)
        low_projector = 0.5 * (eye - sign.to(torch.float32))
        operator = sub._e202_n352_symmetric_square(low_projector)
        operator = sub._e202_n352_symmetric_square(operator)

        if leverage_seed:
            leverage = operator.diagonal(dim1=-2, dim2=-1)
            indices = leverage.topk(rank, dim=-1).indices
            low = operator.gather(
                2, indices[:, None, :].expand(-1, n, -1)
            ).contiguous()
        else:
            low = operator[:, :, :rank].contiguous()
        low = sub._e202_n352_cqr176(low)
        low = operator @ low
        low = sub._e202_n352_cqr176(low)

        torch.set_float32_matmul_precision("highest")
        if leverage_seed:
            high_operator = eye - operator
            high_indices = high_operator.diagonal(
                dim1=-2, dim2=-1
            ).topk(rank, dim=-1).indices
            high = high_operator.gather(
                2, high_indices[:, None, :].expand(-1, n, -1)
            ).contiguous()
            torch.set_float32_matmul_precision("high")
            high = sub._e202_n352_cqr176(high)
            torch.set_float32_matmul_precision("highest")
            high = torch.baddbmm(
                high, low, low.mT @ high, beta=1.0, alpha=-1.0
            )
        else:
            high = eye[:, :, rank:] - low @ low[:, rank:, :].mT
        high = torch.baddbmm(
            high, low, low.mT @ high, beta=1.0, alpha=-1.0
        )
        torch.set_float32_matmul_precision("high")
        high = sub._e202_n352_cqr176(high)
        basis = torch.cat((low, high), dim=-1)
        transformed = basis.mT @ data @ basis
        children = torch.cat(
            (
                transformed[:, :rank, :rank],
                transformed[:, rank:, rank:],
            ),
            dim=0,
        ).contiguous()

        child_vectors, child_values = sub._e202_n352_child176_eigh(children)
        vectors = torch.empty_like(data)
        torch.bmm(
            basis[:, :, :rank],
            child_vectors[:batch],
            out=vectors[:, :, :rank],
        )
        torch.bmm(
            basis[:, :, rank:],
            child_vectors[batch:],
            out=vectors[:, :, rank:],
        )
        values = torch.cat(
            (child_values[:batch], child_values[batch:]), dim=-1
        )
        values, order = values.sort(dim=-1)
        vectors = vectors.gather(
            2, order[:, None, :].expand(-1, n, -1)
        )
        torch.set_float32_matmul_precision("highest")
        gram = vectors.mT @ vectors
        vectors = torch.baddbmm(
            vectors, vectors, gram, beta=1.5, alpha=-0.5
        )
        return vectors, values
    finally:
        torch.set_float32_matmul_precision(previous)
