"""NCU-directed cluster/thread sweep for the n1024 B32 chase.

The simple schedule assigns one independent band block to each CTA at a time.
Cluster16 x 256 threads has the same total threads per matrix as the current
cluster8 x 512 paired schedule, but twice as many independently schedulable
CTAs and no intra-CTA subgroup split.
"""

from __future__ import annotations

import functools
import statistics

import torch

import submission as sub
from reference import generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.e299_band32_n1024_reduction import reduce as reference_reduce
from utils import clear_l2_cache


@functools.cache
def simple_kernel(cluster: int):
    name = f"e436_band32_n1024_cluster{cluster}_simple"
    source = (
        sub._e184_n512_cluster2_source()
        .replace("constexpr int n = 512;", "constexpr int n = 1024;")
        .replace("constexpr int max_blocks = 16;", "constexpr int max_blocks = 32;")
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
def reduce(matrix: torch.Tensor, cluster: int, threads: int):
    output = matrix.clone()
    reflectors = torch.empty(
        (matrix.shape[0], 1024, 32, 64),
        device=matrix.device,
        dtype=torch.float32,
    )
    simple_kernel(cluster).launch(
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
    _, repeated, _, stats = sub._e094_fused_n1024_route(data)
    dynamic = stats[:, 3] / stats[:, 2].clamp_min(1.0e-30)
    ratio = stats[:, 0] / stats[:, 1].clamp_min(1.0e-30).sqrt()
    dense = (
        (dynamic > 1.0e3)
        & (dynamic < 1.0e6)
        & (ratio.abs() < 0.5)
    )
    matrix = data[~(dense | repeated)].contiguous()
    band, _ = sub.dense_to_band32(
        matrix, precision="tf32x3", save_panels=False
    )
    reference, _ = reference_reduce(band)
    configurations = (
        (1, 512),
        (1, 1024),
        (2, 512),
        (2, 768),
        (2, 1024),
        (4, 512),
        (4, 768),
        (4, 1024),
        (8, 256),
        (8, 384),
        (8, 512),
        (8, 768),
        (16, 128),
        (16, 256),
        (16, 384),
        (16, 512),
    )
    for cluster, threads in configurations:
        try:
            function = lambda c=cluster, t=threads: reduce(
                band, c, t
            )
            output, _ = function()
            difference = float((output - reference).abs().amax())
            median, samples = timed(function)
            print(
                cluster,
                threads,
                median,
                samples,
                difference,
                flush=True,
            )
        except Exception as error:
            print(cluster, threads, type(error).__name__, str(error), flush=True)


if __name__ == "__main__":
    main()
