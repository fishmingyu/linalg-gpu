"""Minimal NCU target for the n1024 cluster8 B32 chase."""

from __future__ import annotations

import torch

import submission as sub
from reference import generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.e299_band32_n1024_reduction import reduce


@torch.no_grad()
def main() -> None:
    data = generate_input(
        60, 1024, 2, benchmark_input_seed(770002), "mixed"
    )
    _, repeated, _, stats = sub._e094_fused_n1024_route(data)
    dynamic = stats[:, 3] / stats[:, 2].clamp_min(1.0e-30)
    ratio = stats[:, 0] / stats[:, 1].clamp_min(1.0e-30).sqrt()
    dense = (
        (dynamic > 1.0e3)
        & (dynamic < 1.0e6)
        & (ratio.abs() < 0.5)
    )
    matrix = data[~(dense | repeated)].contiguous()
    band, _ = sub.dense_to_band32(
        matrix, precision="tf32x3", save_panels=False
    )
    reduce(band)
    torch.cuda.synchronize()
    reduce(band)
    torch.cuda.synchronize()


if __name__ == "__main__":
    main()
