"""Phase and numerical profile for the mixed1024 B32 owned exact core.

The goal is to determine whether the three-product TF32 dense-to-band update
can be replaced by one-product TF32, and to attribute any loss of the final
eigendecomposition to a particular mixed-input profile.  This is deliberately
an isolated research driver; it does not alter the submission route.
"""

from __future__ import annotations

import statistics

import torch

import reference as ref
import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.e300_exact1024_band32 import tridiag_solve
from research.e436_band1024_cluster_thread_sweep import reduce
from research.e439_sparse_wy1024_tiling import complete_replay
from research.tmp_mixed1024_owned import mixed_labels
from utils import clear_l2_cache


def timed(function, repeats: int = 5):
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
def exact_mask(data: torch.Tensor):
    _, repeated, _, stats = sub._e094_fused_n1024_route(data)
    dynamic = stats[:, 3] / stats[:, 2].clamp_min(1.0e-30)
    ratio = stats[:, 0] / stats[:, 1].clamp_min(1.0e-30).sqrt()
    dense = (
        (dynamic > 1.0e3)
        & (dynamic < 1.0e6)
        & (ratio.abs() < 0.5)
    )
    return ~(dense | repeated)


@torch.no_grad()
def finish(
    matrix: torch.Tensor,
    precision: str,
    steps: int,
):
    band, panels = sub.dense_to_band32(
        matrix, precision=precision, save_panels=True
    )
    tridiagonal, reflectors = reduce(band, 4, 1024)
    vectors, values = tridiag_solve(tridiagonal, steps=steps)
    vectors = complete_replay(vectors, reflectors, 32, 2, 2)
    vectors = sub.dense_panel_backtransform(
        vectors, panels, precision="highest"
    )
    return vectors, values


@torch.no_grad()
def diagnostics(
    matrix: torch.Tensor,
    labels: torch.Tensor,
    output,
    tag: str,
):
    vectors, values = output
    epsn = torch.finfo(torch.float32).eps * matrix.shape[-1]
    scale = matrix.abs().sum(1).amax(1).clamp_min(1.0e-30)
    eigen = (matrix @ vectors - vectors * values[:, None, :]).abs()
    eigen = eigen.sum(1).amax(1) / (epsn * scale)
    gram = vectors.mT @ vectors
    identity = torch.eye(matrix.shape[-1], device=matrix.device)
    orth = (gram - identity).abs().sum(1).amax(1) / (
        epsn * matrix.shape[-1]
    )
    good, message = check_implementation(matrix, output)
    print(f"{tag} check={good} {message}", flush=True)
    for index, profile in enumerate(ref._MIXED_PROFILES):
        group = labels == index
        if bool(group.any()):
            print(
                f"{tag} profile={profile:10s} count={int(group.sum())} "
                f"eigen_max={float(eigen[group].amax()):.3f} "
                f"orth_max={float(orth[group].amax()):.3f}",
                flush=True,
            )


@torch.no_grad()
def main():
    seed = benchmark_input_seed(770002)
    data = generate_input(60, 1024, 2, seed, "mixed")
    labels = mixed_labels(60, 1024, seed)
    mask = exact_mask(data)
    matrix = data[mask].contiguous()
    labels = labels[mask]
    print(f"exact_count={matrix.shape[0]}", flush=True)

    for precision in ("tf32x3", "tf32"):
        band, panels = sub.dense_to_band32(
            matrix, precision=precision, save_panels=True
        )
        tridiagonal, reflectors = reduce(band, 4, 1024)
        tri_vectors, _ = tridiag_solve(tridiagonal, steps=42)
        phases = (
            (
                "dense_to_band",
                lambda p=precision: sub.dense_to_band32(
                    matrix, precision=p, save_panels=True
                ),
            ),
            ("band_to_tri", lambda: reduce(band, 4, 1024)),
            ("tri_solve42", lambda: tridiag_solve(tridiagonal, steps=42)),
            (
                "band_replay",
                lambda: complete_replay(
                    tri_vectors, reflectors, 32, 2, 2
                ),
            ),
            (
                "dense_replay",
                lambda: sub.dense_panel_backtransform(
                    tri_vectors.clone(), panels, precision="highest"
                ),
            ),
            ("complete42", lambda p=precision: finish(matrix, p, 42)),
        )
        for name, function in phases:
            median, samples = timed(function)
            print(
                f"precision={precision:7s} phase={name:14s} "
                f"median={median:.4f} samples={samples}",
                flush=True,
            )
        diagnostics(
            matrix,
            labels,
            finish(matrix, precision, 42),
            f"{precision}_s42",
        )


if __name__ == "__main__":
    main()
