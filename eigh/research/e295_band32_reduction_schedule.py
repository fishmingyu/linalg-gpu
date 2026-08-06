"""Sweep ownership/threads for the n512 B32-to-tridiagonal chase."""

from __future__ import annotations

import functools
import statistics

import torch

import submission as sub
from reference import generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


@functools.cache
def cluster_kernel(cluster: int):
    if cluster == 1:
        return sub._e095_band32_reduce_kernel()
    if cluster == 2:
        return sub._e184_n512_cluster2_kernel()
    if cluster == 8:
        return sub._e214_n512_cluster8_kernel()
    name = f"e295_band32_n512_cluster{cluster}"
    source = (
        sub._e184_n512_cluster2_source()
        .replace("__cluster_dims__(2, 1, 1)", f"__cluster_dims__({cluster}, 1, 1)")
        .replace("const int batch = blockIdx.x >> 1;", f"const int batch = blockIdx.x / {cluster};")
        .replace("block += 2", f"block += {cluster}")
        .replace(sub._E184_N512_CLUSTER2_NAME, name)
    )
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source, name), name)


@functools.cache
def cluster8_paired_kernel(threads: int):
    half_warps = threads // 64
    name = f"e295_band32_n512_cluster8_paired_t{threads}"
    source = (
        sub._e214_n512_cluster8_source()
        .replace("const int subgroup = paired && warp >= 8;",
                 f"const int subgroup = paired && warp >= {half_warps};")
        .replace("const int local_warp = paired ? (warp & 7) : warp;",
                 f"const int local_warp = paired ? (warp % {half_warps}) : warp;")
        .replace("const int local_warps = paired ? 8 : warps;",
                 f"const int local_warps = paired ? {half_warps} : warps;")
        .replace(sub._E214_N512_CLUSTER8_NAME, name)
    )
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source, name), name)


@torch.no_grad()
def reduce(data: torch.Tensor, cluster: int, threads: int):
    output = data.clone()
    reflectors = torch.empty(
        (data.shape[0], 512, 16, 64), device=data.device, dtype=torch.float32
    )
    kernel = (
        cluster8_paired_kernel(threads)
        if cluster == 8 and threads != 512
        else cluster_kernel(cluster)
    )
    kernel.launch(
        (data.shape[0] * cluster, 1, 1),
        (threads, 1, 1),
        (output, reflectors),
    )
    return output, reflectors


def timed(fn, repeats=10):
    fn()
    torch.cuda.synchronize()
    samples = []
    for _ in range(repeats):
        clear_l2_cache()
        begin = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        begin.record()
        fn()
        end.record()
        end.synchronize()
        samples.append(begin.elapsed_time(end))
    return statistics.mean(samples), statistics.stdev(samples)


@torch.no_grad()
def main():
    mixed = generate_input(
        640, 512, 2, benchmark_input_seed(770001), "mixed"
    )
    band = mixed[sub.mixed_profile_masks(mixed)["band"]].contiguous()
    print(f"band_count={band.shape[0]}")
    configs = (
        (1, 256), (1, 512), (1, 1024),
        (2, 256), (2, 512), (2, 1024),
        (4, 256), (4, 512), (4, 1024),
        (8, 256), (8, 384), (8, 512), (8, 768), (8, 1024),
    )
    reference = reduce(band, 8, 512)[0]
    for cluster, threads in configs:
        fn = lambda c=cluster, t=threads: reduce(band, c, t)
        output = fn()[0]
        error = (output - reference).abs().amax().item()
        mean, std = timed(fn)
        print(
            f"cluster={cluster:2d} threads={threads:4d} "
            f"{mean:9.4f} +/- {std:7.4f} ms maxdiff={error:.3g}"
        )


if __name__ == "__main__":
    main()
