"""Run one current n96 or n128 leaf for source-locked NCU collection.

The parent is used only to capture the exact scored leaf distribution.  NCU
should filter on ``e1282_`` or ``e1284_`` so only the final isolated leaf is
replayed and collected.
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import torch

import submission as sub
from reference import generate_input
from research.benchmark_inputs import benchmark_input_seed


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "728c41c1daeea344677e8e7ecccfd9d183609b23b9a84500111d7c9c4d458d57"


def digest() -> str:
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


@torch.no_grad()
def capture_leaf(mode: str) -> torch.Tensor:
    if mode == "n128":
        data = generate_input(
            640,
            512,
            0,
            benchmark_input_seed(780001),
            "lapack_dense_even_spectrum",
        )
        name = "_e196_lapack_n128_leaf_eigh"
    else:
        data = generate_input(
            640,
            512,
            0,
            benchmark_input_seed(770003),
            "rankdef",
        )
        name = "_e204_rankdef_n96_eigh"
    original = getattr(sub, name)
    captures: list[torch.Tensor] = []

    def wrapper(value):
        if not captures:
            captures.append(value.detach().clone())
        return original(value)

    setattr(sub, name, wrapper)
    try:
        output = sub.custom_kernel(data)
        del output, data
        torch.cuda.synchronize()
    finally:
        setattr(sub, name, original)
    if len(captures) != 1:
        raise RuntimeError(f"capture count {len(captures)}")
    return captures[0]


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("n96", "n128"))
    args = parser.parse_args()
    observed = digest()
    if observed != EXPECTED:
        raise RuntimeError(f"source drift: {observed}")
    leaf = capture_leaf(args.mode)
    function = (
        sub._e196_lapack_n128_leaf_eigh
        if args.mode == "n128"
        else sub._e204_rankdef_n96_eigh
    )
    output = function(leaf)
    torch.cuda.synchronize()
    del output, leaf


if __name__ == "__main__":
    main()
