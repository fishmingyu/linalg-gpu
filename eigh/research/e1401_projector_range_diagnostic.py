"""E1401: separate matrix-sign projector error from range extraction error."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import torch

import submission as sub
from research import e1393_exact31_dense_owned_refresh as screen


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = screen.EXPECTED
OUTPUT = ROOT / "results/e1401_projector_range_diagnostic.json"


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def dct(n, columns, device):
    rows = torch.arange(n, device=device, dtype=torch.float32)[:, None] + 0.5
    cols = torch.arange(columns, device=device, dtype=torch.float32)[None, :]
    result = torch.cos(math.pi * rows * cols / float(n))
    result.mul_(math.sqrt(2.0 / float(n)))
    result[:, 0].mul_(math.sqrt(0.5))
    return result


def row_l1(matrix):
    return matrix.abs().sum(dim=-2).amax(dim=-1)


@torch.no_grad()
def range_stats(matrix, projector, exact_low, seed):
    rank = exact_low.shape[-1]
    sample = projector @ seed
    basis = torch.linalg.qr(sample, mode="reduced")[0][:, :, :rank]
    cross = basis.mT @ matrix @ (torch.eye(
        matrix.shape[-1], device=matrix.device
    )[None] - basis @ basis.mT)
    overlap = exact_low.mT @ seed
    overlap_s = torch.linalg.svdvals(overlap)
    principal_s = torch.linalg.svdvals(exact_low.mT @ basis)
    return {
        "overlap_smin": float(overlap_s[:, -1].item()),
        "overlap_condition": float((overlap_s[:, 0] / overlap_s[:, -1]).item()),
        "principal_smin": float(principal_s[:, -1].item()),
        "cross_relative": float((row_l1(cross) / row_l1(matrix)).item()),
    }


@torch.no_grad()
def diagnose(matrix, precision):
    n = matrix.shape[-1]
    rank = n // 2
    values, vectors = torch.linalg.eigh(matrix)
    center = 0.5 * (values[:, rank - 1] + values[:, rank])
    radius = torch.maximum(
        (values[:, 0] - center).abs(), (values[:, -1] - center).abs()
    ) * 1.2
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision(precision)
    sign = sub._shift_scale_symmetric(matrix, center, radius)
    eye = torch.eye(n, device=matrix.device).expand(1, -1, -1)
    for _ in range(20):
        square = sign @ sign
        sign = torch.baddbmm(sign, sign, square, beta=1.5, alpha=-0.5)
    projector = sub._e485_float_sign_projector(sign)
    torch.set_float32_matmul_precision("highest")
    p2_error = projector @ projector - projector
    commutator = matrix @ projector - projector @ matrix
    symmetry = projector - projector.mT
    eigen_projector = vectors.mT @ projector @ vectors
    ideal_diagonal = torch.cat((
        torch.ones(rank, device=matrix.device),
        torch.zeros(rank, device=matrix.device),
    ))[None]
    diagonal_error = (eigen_projector.diagonal(dim1=-2, dim2=-1) -
                      ideal_diagonal).abs().amax()
    off_diagonal = eigen_projector.clone()
    off_diagonal.diagonal(dim1=-2, dim2=-1).zero_()
    exact_low = vectors[:, :, :rank]
    identity = eye[:, :, :rank].clone()
    cosine = dct(n, rank, matrix.device)[None]
    generator = torch.Generator(device=matrix.device)
    generator.manual_seed(20260706)
    gaussian = torch.randn(
        (1, n, rank), device=matrix.device, generator=generator
    ) / math.sqrt(float(n))
    leverage_indices = projector.diagonal(dim1=-2, dim2=-1).topk(
        rank, dim=-1
    ).indices
    leverage = eye.gather(
        2, leverage_indices[:, None, :].expand(-1, n, -1)
    )
    result = {
        "precision": precision,
        "gap": float((values[:, rank] - values[:, rank - 1]).item()),
        "projector": {
            "trace_error": float((projector.diagonal(
                dim1=-2, dim2=-1
            ).sum(dim=-1) - rank).abs().item()),
            "idempotency_relative": float((row_l1(p2_error) /
                                           row_l1(projector)).item()),
            "commutator_relative": float((row_l1(commutator) /
                                          row_l1(matrix)).item()),
            "symmetry_relative": float((row_l1(symmetry) /
                                        row_l1(projector)).item()),
            "eigenbasis_diagonal_max_error": float(diagonal_error.item()),
            "eigenbasis_offdiag_relative": float(
                (row_l1(off_diagonal) / row_l1(projector)).item()
            ),
        },
        "identity_range": range_stats(matrix, projector, exact_low, identity),
        "dct_range": range_stats(matrix, projector, exact_low, cosine),
        "gaussian_range": range_stats(
            matrix, projector, exact_low, gaussian
        ),
        "leverage_range": range_stats(matrix, projector, exact_low, leverage),
    }
    torch.set_float32_matmul_precision(previous)
    return result


@torch.no_grad()
def main():
    if digest() != EXPECTED:
        raise RuntimeError(digest())
    exact, profiles, _ = screen.exact_input_and_profiles()
    rows = []
    for profile in ("band", "rowscale", "psd", "rankdef", "spectrum"):
        matrix = exact[profiles.index(profile):profiles.index(profile) + 1]
        for precision in ("high", "highest"):
            row = {"profile": profile, **diagnose(matrix, precision)}
            rows.append(row)
            print(json.dumps(row, indent=2), flush=True)
    OUTPUT.write_text(json.dumps({
        "experiment": "E1401 projector versus range extraction diagnostic",
        "submission_sha256": EXPECTED,
        "cases": rows,
        "submission_sha256_at_finish": digest(),
        "submission_modified": False,
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
