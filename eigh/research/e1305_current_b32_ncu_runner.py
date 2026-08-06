"""Source-locked NCU target for E1304's production mixed1024 B32 chase."""

from __future__ import annotations

import hashlib
from pathlib import Path

import torch

import submission as sub
from research import e929_mixed1024_wavefront_b32 as route


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "1486741225c9411a05ddab70ad437f951248459dc765375da1257b6b30f5bed4"


@torch.no_grad()
def main() -> None:
    observed = hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()
    if observed != EXPECTED:
        raise RuntimeError(f"source drift: {observed}")
    matrix = route.matrix_for()
    band = route.common_band(matrix)
    if tuple(band.shape) != (31, 1024, 1024):
        raise RuntimeError(tuple(band.shape))
    for _ in range(2):
        output = sub._e549_band32_to_tridiagonal_n1024(band)
        torch.cuda.synchronize()
        del output


if __name__ == "__main__":
    main()
