"""Test scaled Newton polar repair for inaccurate clustered inverse iterations."""

from __future__ import annotations

import time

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
def metrics(matrix, q, values):
    q64 = q.double()
    eye = torch.eye(1024, device=q.device, dtype=torch.float64)
    orth = (q64.mT @ q64 - eye).abs().sum(1).amax(1)
    residual = (
        matrix.double() @ q64 - q64 * values.double()[:, None, :]
    ).abs().sum(1).amax(1)
    scale = matrix.double().abs().sum(1).amax(1).clamp_min(1.0e-30)
    scaled = residual / (torch.finfo(torch.float32).eps * 1024 * scale)
    return orth, scaled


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
    exact_mask = ~(dense | repeated)
    exact = data[exact_mask].contiguous()
    exact_labels = labels[exact_mask]
    band, panels = sub.dense_to_band32(
        exact, precision="tf32x3", save_panels=True
    )
    tridiagonal, reflectors = reduce(band)
    q, values = tridiag_solve(tridiagonal, steps=30)
    q = sparse_replay(q, reflectors)
    q = sub.dense_panel_backtransform(q, panels, precision="highest")

    # All currently failing profiles have clustered near-null or planted
    # eigenspaces.  This label-derived mask is diagnostic only; a production
    # route must derive an equivalent conservative gate from matrix stats.
    good_profiles = (exact_labels == 1) | (exact_labels == 7)
    matrix = exact[~good_profiles].contiguous()
    values = values[~good_profiles].contiguous()
    labels_bad = exact_labels[~good_profiles]
    q = q[~good_profiles].contiguous()
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    gram = q.mT @ q
    bound = gram.abs().sum(1).amax(1).clamp_min(1.0)
    q = q * bound.rsqrt()[:, None, None]
    eye = torch.eye(1024, device=q.device).expand(q.shape[0], -1, -1)
    torch.cuda.synchronize()
    begin = time.perf_counter()
    for iteration in range(13):
        if iteration:
            gram = q.mT @ q
            q = 0.5 * q @ (3.0 * eye - gram)
        torch.cuda.synchronize()
        orth, scaled = metrics(matrix, q, values)
        print(
            f"iteration={iteration:2d} elapsed_ms={(time.perf_counter()-begin)*1e3:.3f} "
            f"orth_max={float(orth.max()):.4g} eigen_max={float(scaled.max()):.4g}"
        )
        for index, profile in enumerate(ref._MIXED_PROFILES):
            group = labels_bad == index
            if bool(group.any()):
                print(
                    f"  {profile:10s} orth={float(orth[group].amax()):.4g} "
                    f"eigen={float(scaled[group].amax()):.4g}"
                )
    torch.set_float32_matmul_precision(previous)


if __name__ == "__main__":
    main()
