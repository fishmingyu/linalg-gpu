"""E1403: cheap globally distributed coordinate seeds for projector ranges."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import torch

from research import e1393_exact31_dense_owned_refresh as screen
from research.e1402_hybrid_sign_blended_seed import projector_for, row_l1


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = screen.EXPECTED
OUTPUT = ROOT / "results/e1403_sparse_seed_layouts.json"


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def reverse_bits(value, bits):
    result = 0
    for _ in range(bits):
        result = (result << 1) | (value & 1)
        value >>= 1
    return result


def layouts(n):
    rank = n // 2
    bits = n.bit_length() - 1
    return {
        "first": list(range(rank)),
        "even": list(range(0, n, 2)),
        "odd": list(range(1, n, 2)),
        "bitreverse": [reverse_bits(i, bits) for i in range(rank)],
        "stride3": [(3 * i) % n for i in range(rank)],
        "stride5": [(5 * i) % n for i in range(rank)],
        "middle": list(range(rank // 2, rank // 2 + rank)),
    }


@torch.no_grad()
def diagnose(matrix, values, vectors, config):
    n = matrix.shape[-1]
    rank = n // 2
    projector = projector_for(matrix, values, *config)
    eye = torch.eye(n, device=matrix.device)[None]
    exact_low = vectors[:, :, :rank]
    scale = row_l1(matrix)
    rows = []
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    for label, columns in layouts(n).items():
        indices = torch.tensor(columns, device=matrix.device)
        seed = eye.index_select(2, indices)
        overlap_s = torch.linalg.svdvals(exact_low.mT @ seed)
        basis = torch.linalg.qr(projector @ seed, mode="reduced")[0]
        projected = basis.mT @ matrix @ basis
        residual = matrix @ basis - basis @ projected
        principal_s = torch.linalg.svdvals(exact_low.mT @ basis)
        rows.append({
            "layout": label,
            "overlap_smin": float(overlap_s[:, -1].item()),
            "overlap_condition": float((overlap_s[:, 0] /
                                        overlap_s[:, -1]).item()),
            "principal_smin": float(principal_s[:, -1].item()),
            "residual_relative": float((row_l1(residual) / scale).item()),
        })
    torch.set_float32_matmul_precision(previous)
    return rows


@torch.no_grad()
def main():
    if digest() != EXPECTED:
        raise RuntimeError(digest())
    exact, profiles, _ = screen.exact_input_and_profiles()
    cases = []
    for profile in ("band", "rowscale", "psd", "rankdef", "spectrum"):
        matrix = exact[profiles.index(profile):profiles.index(profile) + 1]
        values, vectors = torch.linalg.eigh(matrix)
        configs = []
        for config in ((18, 2), (20, 8)):
            seeds = diagnose(matrix, values, vectors, config)
            configs.append({"steps": list(config), "seeds": seeds})
            print(json.dumps({
                "profile": profile, "steps": config, "seeds": seeds
            }, indent=2), flush=True)
        cases.append({"profile": profile, "configs": configs})
    OUTPUT.write_text(json.dumps({
        "experiment": "E1403 sparse seed layouts",
        "submission_sha256": EXPECTED,
        "cases": cases,
        "submission_sha256_at_finish": digest(),
        "submission_modified": False,
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
