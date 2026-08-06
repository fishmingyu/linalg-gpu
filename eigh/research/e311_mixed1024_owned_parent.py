"""Complete mixed1024 parent using owned B32 exact plus profile repairs."""

from __future__ import annotations

import statistics

import torch

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.e291_mixed1024_rowscale_partition import rowscale1024
from research.e299_band32_n1024_reduction import reduce
from research.e300_exact1024_band32 import tridiag_solve
from research.e301_sparse_wy1024 import sparse_replay
from research.e306_clustered1024_purified import clustered1024
from research.e309_psd_cqr_budget import repair as repair_psd
from research.e310_ranknear_repair_budget import repair as repair_ranknear
from utils import clear_l2_cache


@torch.no_grad()
def final_newton(matrix: torch.Tensor, vectors: torch.Tensor):
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    eye = torch.eye(1024, device=matrix.device).expand(
        matrix.shape[0], -1, -1
    )
    vectors = 0.5 * vectors @ (3.0 * eye - vectors.mT @ vectors)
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
    tridiagonal, reflectors = reduce(band)
    vectors, values = tridiag_solve(tridiagonal, steps=30)
    repaired_q = torch.empty_like(vectors)
    repaired_l = torch.empty_like(values)
    ordinary = ~(ranknear | psd)
    repaired_q[ordinary], repaired_l[ordinary] = (
        vectors[ordinary], values[ordinary]
    )
    if bool(ranknear.any()):
        q, l = repair_ranknear(
            tridiagonal[ranknear].contiguous(),
            vectors[ranknear].contiguous(),
            values[ranknear].contiguous(),
            3,
            2,
        )
        repaired_q[ranknear], repaired_l[ranknear] = q, l
    if bool(psd.any()):
        q, l = repair_psd(
            tridiagonal[psd].contiguous(),
            vectors[psd].contiguous(),
            values[psd].contiguous(),
            3,
            2,
        )
        repaired_q[psd], repaired_l[psd] = q, l

    vectors = sparse_replay(repaired_q, reflectors)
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
def candidate(data: torch.Tensor):
    _, repeated, _, stats = sub._e094_fused_n1024_route(data)
    dynamic = stats[:, 3] / stats[:, 2].clamp_min(1.0e-30)
    ratio = stats[:, 0] / stats[:, 1].clamp_min(1.0e-30).sqrt()
    dense = (
        (dynamic > 1.0e3)
        & (dynamic < 1.0e6)
        & (ratio.abs() < 0.5)
    )
    rowscale = dynamic >= 1.0e6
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
    repeated = repeated & ~(dense | rowscale | clustered)
    exact = ~(dense | repeated | rowscale | clustered)
    print(
        f"counts dense={int(dense.sum())} repeated={int(repeated.sum())} "
        f"rowscale={int(rowscale.sum())} clustered={int(clustered.sum())} "
        f"exact={int(exact.sum())} ranknear={int(ranknear.sum())} "
        f"psd={int(psd.sum())}",
        flush=True,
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
        q, l = final_newton(local, q)
        vectors[repeated], values[repeated] = q, l
    if bool(rowscale.any()):
        q, l = rowscale1024(data[rowscale].contiguous())
        vectors[rowscale], values[rowscale] = q, l
    if bool(clustered.any()):
        q, l = clustered1024(
            data[clustered].contiguous(),
            purification_steps=1,
            cqr_passes=1,
        )
        vectors[clustered], values[clustered] = q, l
    if bool(exact.any()):
        q, l = owned_exact(
            data[exact].contiguous(),
            ranknear[exact],
            psd[exact],
        )
        vectors[exact], values[exact] = q, l
    return vectors, values


def timed(fn, repeats=5):
    fn(); torch.cuda.synchronize(); samples=[]
    for _ in range(repeats):
        clear_l2_cache(); a=torch.cuda.Event(True); b=torch.cuda.Event(True)
        a.record(); out=fn(); b.record(); b.synchronize()
        samples.append(a.elapsed_time(b)); del out
    return statistics.median(samples),samples


@torch.no_grad()
def main():
    data=generate_input(60,1024,2,benchmark_input_seed(770002),"mixed")
    _, repeated, _, stats = sub._e094_fused_n1024_route(data)
    dynamic = stats[:, 3] / stats[:, 2].clamp_min(1.0e-30)
    ratio = stats[:, 0] / stats[:, 1].clamp_min(1.0e-30).sqrt()
    dense = (dynamic > 1.0e3) & (dynamic < 1.0e6) & (ratio.abs() < 0.5)
    rowscale = dynamic >= 1.0e6
    clustered = (dynamic < 1.01) & (ratio > 1.0) & ~repeated
    ranknear = (dynamic >= 1.7) & (dynamic < 2.2) & (ratio > 15.0)
    psd = (dynamic >= 2.2) & (dynamic < 4.0) & (ratio > 10.0)
    exact = ~(dense | repeated | rowscale | clustered)
    phase_functions = (
        ("dense", lambda: sub._dense_1024_specialized(
            data[dense].contiguous(), low_precision_sign=True)),
        ("repeated", lambda: final_newton(
            data[repeated].contiguous(),
            sub.mixed_repeated_krylov_eigh(
                data[repeated].contiguous(), seed_width=112)[0])),
        ("rowscale", lambda: rowscale1024(data[rowscale].contiguous())),
        ("clustered", lambda: clustered1024(
            data[clustered].contiguous(), purification_steps=1, cqr_passes=1)),
        ("owned_exact", lambda: owned_exact(
            data[exact].contiguous(), ranknear[exact], psd[exact])),
    )
    for name, fn in phase_functions:
        phase_median, phase_samples = timed(fn, repeats=3)
        print(f"phase={name} median={phase_median:.4f} samples={phase_samples}")
    median,samples=timed(lambda:candidate(data),repeats=5)
    output=candidate(data); good,message=check_implementation(data,output)
    print(f"median={median:.4f} samples={samples} check={good} {message}")

if __name__=="__main__": main()
