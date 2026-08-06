"""Complete mixed1024 parent with the E439/E443 tuned owned core."""

from __future__ import annotations

import statistics

import torch

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.e306_clustered1024_purified import clustered1024
from research.e310_ranknear_repair_budget import repair as repair_ranknear
from research.e300_exact1024_band32 import tridiag_solve
from research.e434_direct_prefix_repair import repair as repair_prefix
from research.e436_band1024_cluster_thread_sweep import reduce
from research.e439_sparse_wy1024_tiling import complete_replay
from utils import clear_l2_cache


@torch.no_grad()
def final_newton(matrix: torch.Tensor, vectors: torch.Tensor):
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    identity = torch.eye(1024, device=matrix.device).expand(
        matrix.shape[0], -1, -1
    )
    vectors = 0.5 * vectors @ (3.0 * identity - vectors.mT @ vectors)
    values = (vectors * (matrix @ vectors)).sum(1)
    values, order = values.sort(1)
    vectors = vectors.gather(
        2, order[:, None, :].expand(-1, 1024, -1)
    )
    torch.set_float32_matmul_precision(previous)
    return vectors, values


@torch.no_grad()
def owned_exact(
    matrix: torch.Tensor,
    ranknear: torch.Tensor,
    psd: torch.Tensor,
):
    band, panels = sub.dense_to_band32(
        matrix, precision="tf32x3", save_panels=True
    )
    tridiagonal, reflectors = reduce(band, 4, 1024)
    # Forty-two steps make the severe row-scaled subgroup independently
    # orthogonal; only the exact/near nullspaces below still need a repair.
    vectors, values = tridiag_solve(tridiagonal, steps=42)
    repaired_q = vectors.clone()
    repaired_l = values.clone()

    if bool(ranknear.any()):
        q, l = repair_ranknear(
            tridiagonal[ranknear].contiguous(),
            vectors[ranknear].contiguous(),
            values[ranknear].contiguous(),
            2,
            2,
        )
        repaired_q[ranknear], repaired_l[ranknear] = q, l
    if bool(psd.any()):
        q, l = repair_prefix(
            tridiagonal[psd].contiguous(),
            vectors[psd].contiguous(),
            values[psd].contiguous(),
            384,
            1,
            2,
        )
        repaired_q[psd], repaired_l[psd] = q, l

    vectors = complete_replay(repaired_q, reflectors, 32, 2, 2)
    vectors = sub.dense_panel_backtransform(
        vectors, panels, precision="highest"
    )
    if bool(ranknear.any()):
        q, l = final_newton(
            matrix[ranknear].contiguous(), vectors[ranknear].contiguous()
        )
        vectors[ranknear], repaired_l[ranknear] = q, l
    if bool(psd.any()):
        q, l = final_newton(
            matrix[psd].contiguous(), vectors[psd].contiguous()
        )
        vectors[psd], repaired_l[psd] = q, l
    return vectors, repaired_l


@torch.no_grad()
def masks(data: torch.Tensor):
    _, repeated, _, stats = sub._e094_fused_n1024_route(data)
    dynamic = stats[:, 3] / stats[:, 2].clamp_min(1.0e-30)
    ratio = stats[:, 0] / stats[:, 1].clamp_min(1.0e-30).sqrt()
    dense = (
        (dynamic > 1.0e3)
        & (dynamic < 1.0e6)
        & (ratio.abs() < 0.5)
    )
    clustered = (dynamic < 1.01) & (ratio > 1.0) & ~repeated
    ranknear = (
        (dynamic >= 1.7)
        & (dynamic < 2.2)
        & (ratio > 15.0)
    )
    psd = (
        (dynamic >= 2.2)
        & (dynamic < 4.0)
        & (ratio > 10.0)
    )
    repeated = repeated & ~(dense | clustered)
    exact = ~(dense | repeated | clustered)
    return dense, repeated, clustered, exact, ranknear, psd


@torch.no_grad()
def candidate(data: torch.Tensor):
    dense, repeated, clustered, exact, ranknear, psd = masks(data)
    vectors = torch.empty_like(data)
    values = torch.empty(data.shape[:-1], device=data.device)
    if bool(dense.any()):
        q, l = sub._dense_1024_specialized(
            data[dense].contiguous(), low_precision_sign=True
        )
        vectors[dense], values[dense] = q, l
    if bool(repeated.any()):
        local = data[repeated].contiguous()
        q, _ = sub.mixed_repeated_krylov_eigh(local, seed_width=112)
        q, l = final_newton(local, q)
        vectors[repeated], values[repeated] = q, l
    if bool(clustered.any()):
        q, l = clustered1024(
            data[clustered].contiguous(),
            purification_steps=1,
            cqr_passes=1,
        )
        vectors[clustered], values[clustered] = q, l
    if bool(exact.any()):
        q, l = owned_exact(
            data[exact].contiguous(), ranknear[exact], psd[exact]
        )
        vectors[exact], values[exact] = q, l
    return vectors, values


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
    data = generate_input(
        60, 1024, 2, benchmark_input_seed(770002), "mixed"
    )
    dense, repeated, clustered, exact, ranknear, psd = masks(data)
    print(
        f"counts dense={int(dense.sum())} repeated={int(repeated.sum())} "
        f"clustered={int(clustered.sum())} exact={int(exact.sum())} "
        f"ranknear={int(ranknear.sum())} psd={int(psd.sum())}",
        flush=True,
    )
    phases = (
        (
            "dense",
            lambda: sub._dense_1024_specialized(
                data[dense].contiguous(), low_precision_sign=True
            ),
        ),
        (
            "repeated",
            lambda: final_newton(
                data[repeated].contiguous(),
                sub.mixed_repeated_krylov_eigh(
                    data[repeated].contiguous(), seed_width=112
                )[0],
            ),
        ),
        (
            "clustered",
            lambda: clustered1024(
                data[clustered].contiguous(),
                purification_steps=1,
                cqr_passes=1,
            ),
        ),
        (
            "owned_exact",
            lambda: owned_exact(
                data[exact].contiguous(), ranknear[exact], psd[exact]
            ),
        ),
    )
    for name, function in phases:
        median, samples = timed(function, repeats=3)
        print(
            f"phase={name} median={median:.4f} samples={samples}",
            flush=True,
        )
    median, samples = timed(lambda: candidate(data))
    output = candidate(data)
    print(
        f"parent median={median:.4f} samples={samples} "
        f"check={check_implementation(data, output)}",
        flush=True,
    )


if __name__ == "__main__":
    main()
