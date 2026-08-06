"""Minimal NCU driver for the production n=32 Jacobi kernel."""

from __future__ import annotations

import sys
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import submission as sub
from reference import generate_input


@torch.no_grad()
def main() -> None:
    matrix = generate_input(20, 32, 1, 42, "dense")
    for _ in range(4):
        sub._small_jacobi_eigh(matrix)
    torch.cuda.synchronize()
    sub._small_jacobi_eigh(matrix)
    torch.cuda.synchronize()


if __name__ == "__main__":
    main()
