"""E1072: distinguish active reflector changes from unused empty padding."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import torch

import submission as sub
from research import e1057_b32_publish_barrier as harness
from research import e1071_b32_frontier8_end512_validate as candidate
from research import e929_mixed1024_wavefront_b32 as route


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = candidate.EXPECTED
OUTPUT = ROOT / "results/e1072_b32_zeroed_reflector_audit.json"


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


@torch.no_grad()
def chase(matrix, kernel):
    output = matrix.clone()
    reflectors = torch.zeros(
        (matrix.shape[0], 1024, 32, 64), device=matrix.device
    )
    kernel.launch(
        (matrix.shape[0] * 4, 1, 1), (1024, 1, 1), (output, reflectors)
    )
    return output, reflectors


@torch.no_grad()
def main():
    if digest() != EXPECTED:
        raise RuntimeError(digest())
    rows = []
    for rotation in candidate.ROTATIONS:
        matrix = harness.matrix_for(rotation)
        band = route.common_band(matrix)
        production = chase(band, sub._e549_band32_n1024_cluster4_kernel())
        trial = chase(band, candidate.kernel())
        row = {
            "rotation": rotation,
            "band_batch": int(band.shape[0]),
            "matrix_bitwise": bool(torch.equal(production[0], trial[0])),
            "reflectors_bitwise": bool(torch.equal(production[1], trial[1])),
            "matrix_max_abs": float((production[0] - trial[0]).abs().amax()),
            "reflectors_max_abs": float(
                (production[1] - trial[1]).abs().amax()
            ),
        }
        rows.append(row)
        print(row, flush=True)
        del matrix, band, production, trial
    result = {
        "experiment": "E1072 zeroed-reflector audit",
        "submission_sha256": EXPECTED,
        "rows": rows,
        "passed": all(
            row["matrix_bitwise"] and row["reflectors_bitwise"] for row in rows
        ),
        "submission_sha256_at_finish": digest(),
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
