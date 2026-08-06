"""Locate the contiguous eigenvector ranges that need n1024 repair."""

from __future__ import annotations

import torch

import reference as ref
import submission as sub
from reference import generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.e299_band32_n1024_reduction import reduce
from research.e300_exact1024_band32 import tridiag_solve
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
    tridiagonal, _ = reduce(band)
    q, values = tridiag_solve(tridiagonal, steps=30)

    for index, profile in enumerate(ref._MIXED_PROFILES):
        group = torch.nonzero(labels == index).flatten()
        if not group.numel():
            continue
        matrix_id = int(group[0])
        gram = q[matrix_id].mT @ q[matrix_id]
        gram.diagonal().sub_(1.0)
        row_error = gram.abs().sum(1)
        gaps = values[matrix_id, 1:] - values[matrix_id, :-1]
        scale = values[matrix_id].abs().amax().clamp_min(1.0e-30)
        print(
            f"profile={profile:10s} orth_l1={float(row_error.max()):.4g} "
            f"value_scale={float(scale):.4g}"
        )
        for threshold in (1.0e-3, 1.0e-2, 1.0e-1):
            bad = torch.nonzero(row_error > threshold).flatten()
            if bad.numel():
                print(
                    f"  rowerr>{threshold:g}: count={bad.numel()} "
                    f"range=[{int(bad[0])},{int(bad[-1])}]"
                )
        for threshold in (1.0e-8, 1.0e-7, 1.0e-6, 1.0e-5):
            tight = torch.nonzero(gaps < threshold * scale).flatten()
            if tight.numel():
                print(
                    f"  gap<{threshold:g}*scale: count={tight.numel()} "
                    f"range=[{int(tight[0])},{int(tight[-1])+1}]"
                )


if __name__ == "__main__":
    main()
