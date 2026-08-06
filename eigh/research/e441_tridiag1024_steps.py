"""Test whether extra Sturm bisection steps resolve n1024 cluster collapse."""

from __future__ import annotations

import statistics

import torch

import reference as ref
import submission as sub
from research.benchmark_inputs import benchmark_input_seed
from research.e300_exact1024_band32 import tridiag_solve
from research.e436_band1024_cluster_thread_sweep import reduce
from research.tmp_mixed1024_owned import mixed_labels
from reference import generate_input
from utils import clear_l2_cache


def timed(function, repeats=5):
    function()
    torch.cuda.synchronize()
    samples = []
    for _ in range(repeats):
        clear_l2_cache()
        begin = torch.cuda.Event(True)
        end = torch.cuda.Event(True)
        begin.record()
        output = function()
        end.record()
        end.synchronize()
        samples.append(begin.elapsed_time(end))
        del output
    return statistics.median(samples), samples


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
    identity = torch.eye(1024, device=matrix.device)[None]

    for steps in (30, 36, 42, 48, 56):
        function = lambda s=steps: tridiag_solve(tridiagonal, steps=s)
        median, samples = timed(function)
        vectors, values = function()
        orthogonality = (
            (vectors.mT @ vectors - identity).abs().sum(1).amax(1)
        )
        eigen = (
            tridiagonal @ vectors - vectors * values[:, None, :]
        ).abs().sum(1).amax(1)
        scale = tridiagonal.abs().sum(1).amax(1).clamp_min(1.0e-30)
        print(
            f"steps={steps} median={median:.4f} samples={samples}",
            flush=True,
        )
        for index, profile in enumerate(ref._MIXED_PROFILES):
            group = labels == index
            if bool(group.any()):
                print(
                    f"  {profile:10s} count={int(group.sum())} "
                    f"orth={float(orthogonality[group].amax()):.6g} "
                    f"eigen_scaled={float((eigen[group] / scale[group]).amax()):.6g}",
                    flush=True,
                )


if __name__ == "__main__":
    main()
