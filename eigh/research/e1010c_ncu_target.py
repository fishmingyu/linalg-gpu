"""Minimal pooled331 target process for E1010c Nsight Compute runs."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import torch

import submission as sub
from research import e1010c_n320_solve_ownership as exp


EXPECTED = "c7ba2c2c1d917067267e2ce7336728cd4dcb73c3d00b703f8887796f547bde53"


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("reduction", "solve", "backtransform"))
    args = parser.parse_args()
    observed = hashlib.sha256(Path(sub.__file__).read_bytes()).hexdigest()
    if observed != EXPECTED:
        raise RuntimeError(f"frozen source drift: {observed}")
    torch.manual_seed(1010)
    source = torch.randn((331, 320, 320), device="cuda")
    matrix = (0.5 * (source + source.mT)).contiguous()
    del source
    assets = exp.allocate(matrix)

    if args.phase == "reduction":
        exp.reduce_launch(matrix, assets)
        exp.reduce_launch(matrix, assets)
    elif args.phase == "solve":
        exp.reduce_launch(matrix, assets)
        exp.solve_launch(assets, 512)
        exp.solve_launch(assets, 512)
    else:
        exp.reduce_launch(matrix, assets)
        exp.solve_launch(assets, 512)
        torch.cuda.synchronize()
        raw = assets["vectors"].clone()
        for _ in range(2):
            assets["vectors"].copy_(raw)
            exp.replay(assets)
    torch.cuda.synchronize()


if __name__ == "__main__":
    main()
