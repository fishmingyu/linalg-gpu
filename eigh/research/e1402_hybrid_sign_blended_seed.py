"""E1402: hybrid-precision sign and identity/random blended range seeds."""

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
OUTPUT = ROOT / "results/e1402_hybrid_sign_blended_seed.json"
CONFIGS = ((20, 0), (18, 2), (20, 2), (20, 4), (20, 8))
ALPHAS = (0.0, 0.03125, 0.0625, 0.125, 0.25, 1.0)


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def row_l1(matrix):
    return matrix.abs().sum(dim=-2).amax(dim=-1)


@torch.no_grad()
def projector_for(matrix, values, high_steps, highest_steps):
    n = matrix.shape[-1]
    rank = n // 2
    center = 0.5 * (values[:, rank - 1] + values[:, rank])
    radius = torch.maximum(
        (values[:, 0] - center).abs(), (values[:, -1] - center).abs()
    ) * 1.2
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("high")
    sign = sub._shift_scale_symmetric(matrix, center, radius)
    for _ in range(high_steps):
        square = sign @ sign
        sign = torch.baddbmm(sign, sign, square, beta=1.5, alpha=-0.5)
    torch.set_float32_matmul_precision("highest")
    sign = 0.5 * (sign + sign.mT)
    for _ in range(highest_steps):
        square = sign @ sign
        sign = torch.baddbmm(sign, sign, square, beta=1.5, alpha=-0.5)
        sign = 0.5 * (sign + sign.mT)
    projector = sub._e485_float_sign_projector(sign)
    torch.set_float32_matmul_precision(previous)
    return projector


@torch.no_grad()
def diagnose(matrix, values, vectors, high_steps, highest_steps):
    n = matrix.shape[-1]
    rank = n // 2
    projector = projector_for(matrix, values, high_steps, highest_steps)
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    p2_error = projector @ projector - projector
    commutator = matrix @ projector - projector @ matrix
    identity = torch.eye(n, device=matrix.device)[None, :, :rank]
    generator = torch.Generator(device=matrix.device)
    generator.manual_seed(20260706)
    gaussian = torch.randn(
        (1, n, rank), device=matrix.device, generator=generator
    ) / math.sqrt(float(n))
    exact_low = vectors[:, :, :rank]
    scale = row_l1(matrix)
    seed_rows = []
    for alpha in ALPHAS:
        seed = identity + alpha * gaussian
        overlap_s = torch.linalg.svdvals(exact_low.mT @ seed)
        basis = torch.linalg.qr(projector @ seed, mode="reduced")[0]
        projected = basis.mT @ matrix @ basis
        cross = matrix @ basis - basis @ projected
        principal_s = torch.linalg.svdvals(exact_low.mT @ basis)
        seed_rows.append({
            "alpha": alpha,
            "overlap_condition": float((overlap_s[:, 0] /
                                        overlap_s[:, -1]).item()),
            "principal_smin": float(principal_s[:, -1].item()),
            "cross_relative": float((row_l1(cross) / scale).item()),
        })
    result = {
        "high_steps": high_steps,
        "highest_steps": highest_steps,
        "projector_idempotency": float((row_l1(p2_error) /
                                        row_l1(projector)).item()),
        "projector_commutator": float((row_l1(commutator) / scale).item()),
        "seeds": seed_rows,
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
        values, vectors = torch.linalg.eigh(matrix)
        configs = []
        for config in CONFIGS:
            row = diagnose(matrix, values, vectors, *config)
            configs.append(row)
            print(json.dumps({"profile": profile, **row}, indent=2),
                  flush=True)
        rows.append({"profile": profile, "configs": configs})
    OUTPUT.write_text(json.dumps({
        "experiment": "E1402 hybrid sign and blended seed",
        "submission_sha256": EXPECTED,
        "profiles": rows,
        "submission_sha256_at_finish": digest(),
        "submission_modified": False,
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
