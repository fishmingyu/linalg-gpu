"""Separate reflector-chain and tile-update cost in the cluster4 B32 chase."""

from __future__ import annotations

import functools
import statistics

import torch

import submission as sub
from research.e436_band1024_cluster_thread_sweep import reduce as full_reduce
from research.e437_exact1024_cluster4 import exact35
from utils import clear_l2_cache


NAME = "e455_band32_n1024_chain_only"


@functools.cache
def chain_kernel():
    source = (
        sub._e184_n512_cluster2_source()
        .replace("constexpr int n = 512;", "constexpr int n = 1024;")
        .replace("constexpr int max_blocks = 16;", "constexpr int max_blocks = 32;")
        .replace("__cluster_dims__(2, 1, 1)", "__cluster_dims__(4, 1, 1)")
        .replace("const int batch = blockIdx.x >> 1;", "const int batch = blockIdx.x / 4;")
        .replace("block += 2", "block += 4")
        .replace(sub._E184_N512_CLUSTER2_NAME, NAME)
    )
    marker = "        for (int block = rank; block < block_count; block += 4) {"
    begin = source.index(marker)
    tail = "        cluster.sync();\n    }\n}\n"
    if not source.endswith(tail):
        raise RuntimeError("unexpected cluster4 source tail")
    source = source[:begin] + tail
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source, NAME), NAME)


@torch.no_grad()
def chain_only(matrix: torch.Tensor):
    output = matrix.clone()
    reflectors = torch.empty(
        (matrix.shape[0], 1024, 32, 64),
        device=matrix.device,
        dtype=torch.float32,
    )
    chain_kernel().launch(
        (matrix.shape[0] * 4, 1, 1),
        (1024, 1, 1),
        (output, reflectors),
    )
    return output, reflectors


def timed(function, repeats=9):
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
    matrix = exact35()
    band, _ = sub.dense_to_band32(
        matrix, precision="tf32x3", save_panels=False
    )
    for name, function in (
        ("chain_only", lambda: chain_only(band)),
        ("complete", lambda: full_reduce(band, 4, 1024)),
    ):
        median, samples = timed(function)
        print(f"{name} median={median:.4f} samples={samples}", flush=True)


if __name__ == "__main__":
    main()
