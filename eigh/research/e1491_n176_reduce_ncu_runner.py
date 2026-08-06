"""Launch one warmed current n176 reduction for Nsight Compute."""

from __future__ import annotations

import hashlib
from pathlib import Path
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import submission as sub
from reference import generate_input
from research.benchmark_inputs import benchmark_input_seed


EXPECTED = "60029b20fd297b98d128eb3807a8ed47a74532200d25f10da413a10a9c925cbc"


@torch.no_grad()
def launch(data):
    batch = data.shape[0]
    saved = torch.empty_like(data)
    diagonal = torch.empty(data.shape[:-1], device=data.device)
    off = torch.empty_like(diagonal)
    timers = torch.empty((batch, 5), device=data.device, dtype=torch.int64)
    sub._e185_reduce176_block4_kernel().launch(
        (batch, 1, 1),
        (768, 1, 1),
        (data, saved, diagonal, off, timers),
        shared_mem=sub._E185_N176_BLOCK4_SHARED_BYTES,
    )
    return saved, diagonal, off, timers


@torch.no_grad()
def main():
    digest = hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()
    if digest != EXPECTED:
        raise RuntimeError(f"source drift: {digest}")
    data = generate_input(40, 176, 1, benchmark_input_seed(423011), "dense")
    warm = launch(data)
    torch.cuda.synchronize()
    del warm
    measured = launch(data)
    torch.cuda.synchronize()
    del measured


if __name__ == "__main__":
    main()
