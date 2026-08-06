"""TF32 B32 exact core with one tridiagonal-space polar step.

The eigensolver's eigenvalues are already accurate.  Its occasional failure is
small loss of mutual orthogonality, so repair Q before either reflector replay
and keep the original eigenvalues.  This removes the expensive A@Q Rayleigh
product from E541 and lets one batch-wide GEMM pair replace several fragmented
profile repairs.
"""

from __future__ import annotations

import statistics

import torch

import submission as sub
from reference import check_implementation, generate_input
from research.e300_exact1024_band32 import tridiag_solve
from research.e306_clustered1024_purified import clustered1024
from research.e436_band1024_cluster_thread_sweep import reduce
from research.e439_sparse_wy1024_tiling import complete_replay
from utils import clear_l2_cache


POLAR_PRECISION = "highest"
TRI_STEPS = 48
POLAR_STEPS = 1


@torch.no_grad()
def polar(vectors: torch.Tensor):
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision(POLAR_PRECISION)
    identity = torch.eye(1024, device=vectors.device).expand(
        vectors.shape[0], -1, -1
    )
    for _ in range(POLAR_STEPS):
        vectors = 0.5 * vectors @ (3.0 * identity - vectors.mT @ vectors)
    torch.set_float32_matmul_precision(previous)
    return vectors


@torch.no_grad()
def owned_exact(matrix: torch.Tensor):
    band, panels = sub.dense_to_band32(
        matrix, precision="tf32", save_panels=True
    )
    tridiagonal, reflectors = reduce(band, 4, 1024)
    vectors, values = tridiag_solve(tridiagonal, steps=TRI_STEPS)
    vectors = polar(vectors)
    vectors = complete_replay(vectors, reflectors, 32, 2, 2)
    vectors = sub.dense_panel_backtransform(
        vectors, panels, precision="highest"
    )
    return vectors, values


@torch.no_grad()
def masks(
    data: torch.Tensor,
    repeated: torch.Tensor | None = None,
    stats: torch.Tensor | None = None,
):
    if repeated is None or stats is None:
        _, repeated, _, stats = sub._e094_fused_n1024_route(data)
    dynamic = stats[:, 3] / stats[:, 2].clamp_min(1.0e-30)
    ratio = stats[:, 0] / stats[:, 1].clamp_min(1.0e-30).sqrt()
    dense = (
        (dynamic > 1.0e3)
        & (dynamic < 1.0e6)
        & (ratio.abs() < 0.5)
    )
    clustered = (dynamic < 1.01) & (ratio > 1.0) & ~repeated
    ranknear = (dynamic >= 1.7) & (dynamic < 2.2) & (ratio > 15.0)
    psd = (dynamic >= 2.2) & (dynamic < 4.0) & (ratio > 10.0)
    repeated = repeated & ~(dense | clustered)
    exact = ~(dense | repeated | clustered)
    return dense, repeated, clustered, exact, ranknear, psd


@torch.no_grad()
def candidate(
    data: torch.Tensor,
    repeated: torch.Tensor | None = None,
    stats: torch.Tensor | None = None,
):
    dense, repeated, clustered, exact, _, _ = masks(
        data, repeated, stats
    )
    vectors = torch.empty_like(data)
    values = torch.empty(data.shape[:-1], device=data.device)
    if bool(dense.any()):
        q, l = sub._dense_1024_specialized(
            data[dense].contiguous(), low_precision_sign=True
        )
        vectors[dense], values[dense] = q, l
    if bool(repeated.any()):
        local = data[repeated].contiguous()
        q, l = sub.mixed_repeated_krylov_eigh(local, seed_width=112)
        previous = torch.get_float32_matmul_precision()
        torch.set_float32_matmul_precision("highest")
        identity = torch.eye(1024, device=data.device).expand(
            local.shape[0], -1, -1
        )
        q = 0.5 * q @ (3.0 * identity - q.mT @ q)
        torch.set_float32_matmul_precision(previous)
        vectors[repeated], values[repeated] = q, l
    if bool(clustered.any()):
        q, l = clustered1024(
            data[clustered].contiguous(), purification_steps=1, cqr_passes=1
        )
        vectors[clustered], values[clustered] = q, l
    if bool(exact.any()):
        q, l = owned_exact(data[exact].contiguous())
        vectors[exact], values[exact] = q, l
    return vectors, values


def timed(function, repeats=7):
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
    for seed in (
        770044,
        874773,
        979502,
        1084231,
        1188960,
        1293689,
        1398418,
        1503147,
        1607876,
        1712605,
        1817334,
        1922063,
    ):
        data = generate_input(60, 1024, 2, seed, "mixed")
        if seed == 770044:
            median, samples = timed(lambda: candidate(data))
            print(f"seed={seed} median={median:.4f} samples={samples}")
        output = candidate(data)
        print(
            f"seed={seed} check={check_implementation(data, output)}",
            flush=True,
        )


if __name__ == "__main__":
    main()
