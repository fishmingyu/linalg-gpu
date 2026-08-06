"""Clustered n256 B32 chase for the mixed PSD/rowscale shared leaf.

The existing n256 solver assigns one CTA to every matrix.  Reflector creation
is a serial column chain, but the diagonal/cross tiles within a column are
independent.  This prototype redundantly creates the short reflector chain in
each CTA of a cluster and partitions those tile updates across cluster ranks.
"""

from __future__ import annotations

from functools import lru_cache
import statistics

import torch

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


@lru_cache(maxsize=None)
def cluster_kernel(cluster_size: int):
    if cluster_size not in (2, 4, 8):
        raise ValueError(cluster_size)
    shift = {2: 1, 4: 2, 8: 3}[cluster_size]
    name = f"research_n256_band32_cluster{cluster_size}"
    source = (
        sub._e150_n352_cluster2_source()
        .replace("constexpr int n = 352;", "constexpr int n = 256;")
        .replace("constexpr int max_blocks = 11;", "constexpr int max_blocks = 8;")
        .replace(
            "__cluster_dims__(2, 1, 1)",
            f"__cluster_dims__({cluster_size}, 1, 1)",
        )
        .replace(
            "const int batch = blockIdx.x >> 1;",
            f"const int batch = blockIdx.x >> {shift};",
        )
        .replace("block += 2", f"block += {cluster_size}")
        .replace(sub._E150_N352_CLUSTER2_NAME, name)
    )
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source, name), name)


@torch.no_grad()
def cluster_reduce(matrix: torch.Tensor, cluster_size: int, threads: int = 512):
    output = matrix.clone()
    reflectors = torch.empty(
        (matrix.shape[0], 256, 8, 64),
        device=matrix.device,
        dtype=torch.float32,
    )
    cluster_kernel(cluster_size).launch(
        (matrix.shape[0] * cluster_size, 1, 1),
        (threads, 1, 1),
        (output, reflectors),
    )
    return output, reflectors


def timed(function, repeats=7, warmup=2):
    for _ in range(warmup):
        output = function()
        del output
    torch.cuda.synchronize()
    samples = []
    last = None
    for _ in range(repeats):
        clear_l2_cache()
        begin = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        begin.record()
        last = function()
        end.record()
        end.synchronize()
        samples.append(begin.elapsed_time(end))
    return statistics.median(samples), samples, last


@torch.no_grad()
def main():
    data = generate_input(
        640, 512, 2, benchmark_input_seed(770001), "mixed"
    )
    masks = sub.mixed_profile_masks(data)
    psd = data[masks["psd"]].contiguous()
    rowscale = data[masks["rowscale"]].contiguous()
    print(f"psd={psd.shape[0]} rowscale={rowscale.shape[0]}", flush=True)

    # Materialize the exact n256 leaf batch using the same operations as the
    # production parent, so reduction timing sees the authoritative layout.
    top = sub._e084_cholesky_orthonormalize256(
        psd[:, :, :256].contiguous(),
        passes=1,
        ridge=1.0e-6,
        final_ridge=1.0e-8,
    )
    full = sub.mixed_qr_active(
        (psd @ top).contiguous(), complete=True, module=None
    )
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    gram = full.mT @ full
    full = torch.baddbmm(full, full, gram, beta=1.5, alpha=-0.5)
    top = full[:, :, :256]
    projected = top.mT @ psd @ top
    leaves = torch.cat(
        (projected, rowscale[:, :256, :256].contiguous()), dim=0
    )
    torch.set_float32_matmul_precision(previous)

    thread_rows = []
    for threads in (128, 256, 512, 768, 1024):
        median, samples, reduced = timed(
            lambda threads=threads: sub.band32_to_tridiagonal(
                leaves, threads=threads
            )
        )
        thread_rows.append((median, threads, samples, reduced))
        print(
            f"reduce single threads={threads} ms={median:.6f} "
            f"samples={samples}",
            flush=True,
        )
    baseline_ms, baseline_threads, baseline_samples, baseline_reduced = min(
        thread_rows, key=lambda row: row[0]
    )
    print(
        f"reduce best_single threads={baseline_threads} ms={baseline_ms:.6f}",
        flush=True,
    )
    rows = []
    for cluster_size in (2, 4, 8):
        median, samples, reduced = timed(
            lambda cluster_size=cluster_size: cluster_reduce(
                leaves, cluster_size
            )
        )
        tri_delta = float(
            (reduced[0] - baseline_reduced[0]).abs().amax().item()
        )
        rows.append((median, cluster_size, reduced))
        print(
            f"reduce cluster={cluster_size} ms={median:.6f} "
            f"speedup={baseline_ms / median:.3f} max_tri_delta={tri_delta:.3g} "
            f"samples={samples}",
            flush=True,
        )

    best_ms, best_cluster, _ = min(rows, key=lambda row: row[0])
    original = sub.band32_to_tridiagonal
    try:
        sub.band32_to_tridiagonal = (
            lambda matrix, **_: cluster_reduce(matrix, best_cluster)
        )
        parent_ms, parent_samples, output = timed(
            lambda: sub.mixed_psd_rowscale_fused(
                psd, rowscale, qr_module=None
            ),
            repeats=5,
        )
    finally:
        sub.band32_to_tridiagonal = original

    psd_output, rowscale_output = output
    psd_good, psd_message = check_implementation(psd, psd_output)
    rowscale_good, rowscale_message = check_implementation(
        rowscale, rowscale_output
    )
    print(
        f"best_cluster={best_cluster} leaf_reduction_ms={best_ms:.6f} "
        f"parent_ms={parent_ms:.6f} samples={parent_samples}",
        flush=True,
    )
    print(f"psd_correct={psd_good} {psd_message}", flush=True)
    print(
        f"rowscale_correct={rowscale_good} {rowscale_message}",
        flush=True,
    )


if __name__ == "__main__":
    main()
