"""Inspect reducible-block structure behind clustered tridiagonal failures."""

from __future__ import annotations

import torch

import reference as ref
import submission as sub
from reference import generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.e300_exact1024_band32 import tridiag_solve
from research.e436_band1024_cluster_thread_sweep import reduce
from research.tmp_mixed1024_owned import mixed_labels


@torch.no_grad()
def main():
    seed = benchmark_input_seed(770002)
    data = generate_input(60, 1024, 2, seed, "mixed")
    labels = mixed_labels(60, 1024, seed)
    _, repeated, _, stats = sub._e094_fused_n1024_route(data)
    dynamic = stats[:, 3] / stats[:, 2].clamp_min(1.0e-30)
    ratio = stats[:, 0] / stats[:, 1].clamp_min(1.0e-30).sqrt()
    dense = (
        (dynamic > 1.0e3)
        & (dynamic < 1.0e6)
        & (ratio.abs() < 0.5)
    )
    mask = ~(dense | repeated)
    matrix = data[mask].contiguous()
    labels = labels[mask]
    band, _ = sub.dense_to_band32(
        matrix, precision="tf32x3", save_panels=False
    )
    tridiagonal, _ = reduce(band, 4, 1024)
    _, values = tridiag_solve(tridiagonal, steps=42)
    diagonal = tridiagonal.diagonal(dim1=-2, dim2=-1)
    off = tridiagonal.diagonal(offset=-1, dim1=-2, dim2=-1).abs()
    scale = torch.maximum(diagonal.abs().amax(1), off.amax(1))
    gap = values[:, 1:] - values[:, :-1]

    thresholds = (1.0e-4, 1.0e-5, 1.0e-6, 1.0e-7, 1.0e-8, 1.0e-9)
    for index, profile in enumerate(ref._MIXED_PROFILES):
        group = labels == index
        if not bool(group.any()):
            continue
        local_off = off[group]
        local_scale = scale[group, None]
        local_gap = gap[group]
        print(f"profile={profile} count={int(group.sum())}", flush=True)
        for threshold in thresholds:
            counts = (local_off <= threshold * local_scale).sum(1)
            print(
                f"  off_rel<={threshold:.0e}: "
                f"min={int(counts.min())} max={int(counts.max())} "
                f"values={counts.tolist()}",
                flush=True,
            )
        for threshold in (1.0e-5, 1.0e-6, 1.0e-7, 1.0e-8):
            counts = (
                local_gap
                <= threshold * values[group].abs().amax(1, keepdim=True).clamp_min(1.0)
            ).sum(1)
            print(
                f"  gap_rel<={threshold:.0e}: "
                f"min={int(counts.min())} max={int(counts.max())} "
                f"values={counts.tolist()}",
                flush=True,
            )
        smallest = (local_off / local_scale).sort(1).values[:, :12]
        print(f"  smallest_off_rel={smallest.tolist()}", flush=True)


if __name__ == "__main__":
    main()
