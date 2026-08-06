"""One-product-TF32 B32 core with the proven ranknear/PSD repairs."""

from __future__ import annotations

import statistics

import torch

import submission as sub
from reference import check_implementation, generate_input
from research.e300_exact1024_band32 import tridiag_solve
from research.e306_clustered1024_purified import clustered1024
from research.e310_ranknear_repair_budget import repair as repair_ranknear
from research.e434_direct_prefix_repair import repair as repair_prefix
from research.e436_band1024_cluster_thread_sweep import reduce
from research.e439_sparse_wy1024_tiling import complete_replay
from research.e444_mixed1024_tuned_owned import final_newton, masks
from utils import clear_l2_cache


@torch.no_grad()
def owned_exact(matrix: torch.Tensor, ranknear: torch.Tensor, psd: torch.Tensor):
    band, panels = sub.dense_to_band32(
        matrix, precision="tf32", save_panels=True
    )
    tridiagonal, reflectors = reduce(band, 4, 1024)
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
            data[clustered].contiguous(), purification_steps=1, cqr_passes=1
        )
        vectors[clustered], values[clustered] = q, l
    if bool(exact.any()):
        q, l = owned_exact(
            data[exact].contiguous(), ranknear[exact], psd[exact]
        )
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
    for seed in (770044, 874773, 1084231, 1398418, 1503147, 1607876):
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
