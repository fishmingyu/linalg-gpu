"""Localize positive384's data-dependent top-16 repair columns."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import submission as sub
from eval import _combine
from reference import generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.e729_lowrank_known_spectrum import candidate_positive


EXPECTED_HASH = "20eae6dc0b3a4f7dfa43f66df2dbc112d071524a7b1d47c3219674a150af7582"
OUTPUT = ROOT / "results/e730_lowrank_top16_localization.json"
ROTATIONS = (None, 17, 5907, 99173, 20260703, 1, 65536, 7919)
ORIGINAL = sub._e212_mixed_positive384_eigh


def source_hash():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def matrix_for(rotation):
    declared = 770001 if rotation is None else _combine(770001, rotation)
    return generate_input(
        640, 512, 2, benchmark_input_seed(declared), "mixed"
    ), declared


@torch.no_grad()
def capture_projected(matrix):
    captured = []

    def capture(projected):
        captured.append(projected.detach().clone())
        return ORIGINAL(projected)

    sub._e212_mixed_positive384_eigh = capture
    try:
        output = sub.custom_kernel(matrix)
        torch.cuda.synchronize()
        del output
    finally:
        sub._e212_mixed_positive384_eigh = ORIGINAL
    if len(captured) != 1:
        raise RuntimeError(f"expected one capture, got {len(captured)}")
    return captured[0]


@torch.no_grad()
def main():
    if source_hash() != EXPECTED_HASH:
        raise RuntimeError(f"source drift: {source_hash()}")
    rows = []
    histogram = torch.zeros(384, dtype=torch.int64, device="cuda")
    for rotation_seed in ROTATIONS:
        matrix, declared = matrix_for(rotation_seed)
        projected = capture_projected(matrix)
        previous = torch.get_float32_matmul_precision()
        torch.set_float32_matmul_precision("high")
        try:
            vectors, _ = candidate_positive(projected, analytic=True)
            rayleigh = vectors.mT @ (projected @ vectors)
            diagonal = rayleigh.diagonal(dim1=-2, dim2=-1)
            energy = (
                rayleigh - torch.diag_embed(diagonal)
            ).square().sum(dim=-1)
            indices = energy.topk(16, dim=-1).indices
        finally:
            torch.set_float32_matmul_precision(previous)
        histogram.scatter_add_(
            0, indices.reshape(-1), torch.ones_like(indices).reshape(-1)
        )
        boundaries = torch.tensor(
            (0, 48, 96, 144, 192, 240, 288, 336, 383),
            device=indices.device,
        )
        distance = (
            indices[:, :, None] - boundaries[None, None, :]
        ).abs().amin(dim=-1)
        rows.append({
            "rotation": rotation_seed,
            "declared_seed": declared,
            "matrix_count": int(projected.shape[0]),
            "within_2": int((distance <= 2).sum().item()),
            "within_4": int((distance <= 4).sum().item()),
            "within_8": int((distance <= 8).sum().item()),
            "within_12": int((distance <= 12).sum().item()),
            "within_16": int((distance <= 16).sum().item()),
            "total": int(distance.numel()),
            "per_boundary": {
                str(boundary): int(
                    ((indices - boundary).abs() <= 8).sum().item()
                )
                for boundary in boundaries.cpu().tolist()
            },
        })
        print(rows[-1], flush=True)
        del matrix, projected, vectors, rayleigh, diagonal, energy, indices
    top = histogram.topk(96)
    result = {
        "experiment": "E730 lowrank positive384 top16 localization",
        "submission_sha256": source_hash(),
        "rows": rows,
        "top_histogram": [
            {"index": int(index), "count": int(count)}
            for count, index in zip(top.values.cpu(), top.indices.cpu())
        ],
        "histogram": [int(x) for x in histogram.cpu().tolist()],
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result["top_histogram"][:32], indent=2), flush=True)


if __name__ == "__main__":
    main()
