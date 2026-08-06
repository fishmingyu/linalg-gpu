"""One warm dense512 call followed by one isolated n160 EVD for NCU."""

from __future__ import annotations

import hashlib
from pathlib import Path

import torch

import submission as sub
from reference import generate_input
from research.benchmark_inputs import benchmark_input_seed


EXPECTED = "7417ba4a646439723729f2001dc7f6f2de3a4d375ef2472982843685fe20841d"


@torch.no_grad()
def main():
    observed = hashlib.sha256(Path(sub.__file__).read_bytes()).hexdigest()
    if observed != EXPECTED:
        raise RuntimeError(f"source drift: {observed}")
    data = generate_input(
        640, 512, 2, benchmark_input_seed(1029), "dense"
    )
    original = sub._e107_eigh160
    captured = None

    def wrapped(matrix):
        nonlocal captured
        captured = matrix.detach().clone()
        return original(matrix)

    sub._e107_eigh160 = wrapped
    try:
        output = sub._e083_dense512_impl(data, safe_split=False)
    finally:
        sub._e107_eigh160 = original
    del output, data
    if captured is None or captured.shape != (1280, 160, 160):
        raise RuntimeError(f"capture failed: {None if captured is None else captured.shape}")
    torch.cuda.synchronize()
    # NCU uses --launch-skip 1: the parent warm launch is skipped and this
    # isolated launch is collected.
    output = original(captured)
    torch.cuda.synchronize()
    del output


if __name__ == "__main__":
    main()
