"""Measure whether extra Sturm bits remove n1024 orthogonality repairs."""

from __future__ import annotations

import torch

import reference as ref
import submission as sub
from reference import generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.e299_band32_n1024_reduction import reduce
from research.e300_exact1024_band32 import tridiag_solve
from research.e301_sparse_wy1024 import sparse_replay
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
    band, panels = sub.dense_to_band32(
        matrix, precision="tf32x3", save_panels=True
    )
    tridiagonal, reflectors = reduce(band)
    eye = torch.eye(1024, device=data.device, dtype=torch.float64)

    for steps in (24, 27, 30):
        begin = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        begin.record()
        vectors, values = tridiag_solve(tridiagonal, steps=steps)
        vectors = sparse_replay(vectors, reflectors)
        vectors = sub.dense_panel_backtransform(
            vectors, panels, precision="highest"
        )
        end.record()
        end.synchronize()
        q64 = vectors.double()
        orth = (q64.mT @ q64 - eye).abs().sum(1).amax(1)
        residual = (
            matrix.double() @ q64 - q64 * values.double()[:, None, :]
        ).abs().sum(1).amax(1)
        scale = matrix.double().abs().sum(1).amax(1).clamp_min(1.0e-30)
        scaled = residual / (torch.finfo(torch.float32).eps * 1024 * scale)
        print(f"steps={steps} replay_tail_ms={begin.elapsed_time(end):.4f}")
        for index, profile in enumerate(ref._MIXED_PROFILES):
            group = labels == index
            if bool(group.any()):
                print(
                    f"  {profile:10s} count={int(group.sum())} "
                    f"orth={float(orth[group].amax()):.4g} "
                    f"scaled_eigen={float(scaled[group].amax()):.4g}"
                )


if __name__ == "__main__":
    main()
