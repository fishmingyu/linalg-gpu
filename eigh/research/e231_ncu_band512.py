"""Minimal Nsight Compute target for the E220 n512 B32 chase."""

from __future__ import annotations

import torch

import submission as sub
from reference import generate_input
from research.benchmark_inputs import benchmark_input_seed


@torch.no_grad()
def main():
    data = generate_input(
        640, 512, 2, benchmark_input_seed(770001), "mixed"
    )
    band = data[sub.mixed_profile_masks(data)["band"]].contiguous()
    for _ in range(2):
        output = sub._e214_band32_to_tridiagonal_n512(band)
    torch.cuda.synchronize()
    print(float(output[0][0, 0, 0]))


if __name__ == "__main__":
    main()
