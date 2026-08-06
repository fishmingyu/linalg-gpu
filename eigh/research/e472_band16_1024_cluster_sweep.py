"""Cluster/thread ownership sweep for the true B16 n1024 chase."""

from __future__ import annotations

import functools
import statistics

import torch

import submission as sub
from reference import generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.e471_dense_to_band16_1024 import dense_to_band16
from research.prototype_exact1024 import band16_to_tridiagonal
from utils import clear_l2_cache


@functools.cache
def kernel(cluster: int):
    name = f"e472_band16_n1024_cluster{cluster}_simple"
    source = (
        sub._e184_n512_cluster2_source()
        .replace("constexpr int n = 512;", "constexpr int n = 1024;")
        .replace("constexpr int bandwidth = 32;", "constexpr int bandwidth = 16;")
        .replace("constexpr int max_blocks = 16;", "constexpr int max_blocks = 64;")
        .replace("__cluster_dims__(2, 1, 1)", f"__cluster_dims__({cluster}, 1, 1)")
        .replace("const int batch = blockIdx.x >> 1;", f"const int batch = blockIdx.x / {cluster};")
        .replace("block += 2", f"block += {cluster}")
        .replace(sub._E184_N512_CLUSTER2_NAME, name)
    )
    result = sub.CUDAKernel(sub._fast_nvrtc_compile(source, name), name)
    if cluster == 16:
        result.set_attribute(14, 1)
    return result


@torch.no_grad()
def reduce(matrix, cluster, threads):
    output = matrix.clone()
    reflectors = torch.empty(
        (matrix.shape[0], 1024, 64, 64),
        device=matrix.device, dtype=torch.float32,
    )
    kernel(cluster).launch(
        (matrix.shape[0] * cluster, 1, 1),
        (threads, 1, 1),
        (output, reflectors),
    )
    return output, reflectors


def timed(function, repeats=7):
    function()
    torch.cuda.synchronize()
    samples = []
    for _ in range(repeats):
        clear_l2_cache()
        begin, end = torch.cuda.Event(True), torch.cuda.Event(True)
        begin.record()
        result = function()
        end.record()
        end.synchronize()
        samples.append(begin.elapsed_time(end))
        del result
    return statistics.median(samples), samples


@torch.no_grad()
def main():
    data = generate_input(
        60, 1024, 2, benchmark_input_seed(770002), "mixed"
    )
    _, repeated, _, stats = sub._e094_fused_n1024_route(data)
    dynamic = stats[:, 3] / stats[:, 2].clamp_min(1.0e-30)
    ratio = stats[:, 0] / stats[:, 1].clamp_min(1.0e-30).sqrt()
    dense = (
        (dynamic > 1.0e3) & (dynamic < 1.0e6) & (ratio.abs() < 0.5)
    )
    exact = data[~(dense | repeated)].contiguous()
    band, _ = dense_to_band16(exact, save_panels=False)
    reference, _ = band16_to_tridiagonal(band)
    configurations = (
        (2, 512), (2, 1024),
        (4, 256), (4, 512), (4, 768), (4, 1024),
        (8, 128), (8, 256), (8, 384), (8, 512),
        (16, 128), (16, 256), (16, 384),
    )
    for cluster, threads in configurations:
        try:
            function = lambda c=cluster, t=threads: reduce(band, c, t)
            output, _ = function()
            difference = (output - reference).abs().amax().item()
            median, samples = timed(function)
            print(
                f"cluster={cluster} threads={threads} median={median:.6f} "
                f"difference={difference:.8g} samples={samples}", flush=True,
            )
        except Exception as error:
            torch.cuda.synchronize()
            print(
                f"cluster={cluster} threads={threads} ERROR "
                f"{type(error).__name__}: {error}", flush=True,
            )


if __name__ == "__main__":
    main()
