"""Scale the E214 cluster8 B32 chase from n512 to n1024."""

from __future__ import annotations

import functools
import statistics

import torch

import submission as sub
from reference import generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


NAME = "e299_band32_n1024_cluster8"


@functools.cache
def kernel():
    source = (
        sub._e214_n512_cluster8_source()
        .replace("constexpr int n = 512;", "constexpr int n = 1024;")
        .replace("constexpr int max_blocks = 16;", "constexpr int max_blocks = 32;")
        .replace(sub._E214_N512_CLUSTER8_NAME, NAME)
    )
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source, NAME), NAME)


@functools.cache
def cluster16_kernel():
    name = "e299_band32_n1024_cluster16"
    source = (
        sub._e214_n512_cluster8_source()
        .replace("constexpr int n = 512;", "constexpr int n = 1024;")
        .replace("constexpr int max_blocks = 16;", "constexpr int max_blocks = 32;")
        .replace("__cluster_dims__(8, 1, 1)", "__cluster_dims__(16, 1, 1)")
        .replace("const int batch = blockIdx.x >> 3;", "const int batch = blockIdx.x >> 4;")
        .replace(
            "block_wave += (block_wave + 9 < block_count ? 16 : 8)",
            "block_wave += (block_wave + 17 < block_count ? 32 : 16)",
        )
        .replace("block_wave + 9 < block_count", "block_wave + 17 < block_count")
        .replace("block_wave + subgroup * 8", "block_wave + subgroup * 16")
        .replace(sub._E214_N512_CLUSTER8_NAME, name)
    )
    result = sub.CUDAKernel(sub._fast_nvrtc_compile(source, name), name)
    result.set_attribute(14, 1)
    return result


@functools.cache
def cluster8_quad_kernel():
    name = "e299_band32_n1024_cluster8_quad"
    source = (
        sub._e214_n512_cluster8_source()
        .replace("constexpr int n = 512;", "constexpr int n = 1024;")
        .replace("constexpr int max_blocks = 16;", "constexpr int max_blocks = 32;")
        .replace("float left_projection[2][storage_band];",
                 "float left_projection[4][storage_band];")
        .replace("float right_projection[2][storage_band];",
                 "float right_projection[4][storage_band];")
        .replace("float scalar[2];", "float scalar[4];")
        .replace(
            "for (int block_wave = rank; block_wave < block_count; "
            "block_wave += (block_wave + 9 < block_count ? 16 : 8)) {\n"
            "            const bool paired = block_wave + 9 < block_count;\n"
            "            const int subgroup = paired && warp >= 8;\n"
            "            const int local_warp = paired ? (warp & 7) : warp;\n"
            "            const int local_warps = paired ? 8 : warps;",
            "for (int block_wave = rank; block_wave < block_count; "
            "block_wave += (block_wave + 25 < block_count ? 32 : "
            "(block_wave + 9 < block_count ? 16 : 8))) {\n"
            "            const bool quad = block_wave + 25 < block_count;\n"
            "            const bool paired = !quad && block_wave + 9 < block_count;\n"
            "            const int subgroup = quad ? (warp >> 2) : "
            "(paired && warp >= 8);\n"
            "            const int local_warp = quad ? (warp & 3) : "
            "(paired ? (warp & 7) : warp);\n"
            "            const int local_warps = quad ? 4 : "
            "(paired ? 8 : warps);",
        )
        .replace(sub._E214_N512_CLUSTER8_NAME, name)
    )
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source, name), name)


@torch.no_grad()
def reduce(matrix: torch.Tensor, cluster: int = 8):
    output = matrix.clone()
    reflectors = torch.empty(
        (matrix.shape[0], 1024, 32, 64),
        device=matrix.device,
        dtype=torch.float32,
    )
    selected = (
        cluster16_kernel()
        if cluster == 16
        else cluster8_quad_kernel()
        if cluster == 84
        else kernel()
    )
    cluster_size = 8 if cluster == 84 else cluster
    selected.launch(
        (matrix.shape[0] * cluster_size, 1, 1),
        (512, 1, 1),
        (output, reflectors),
    )
    return output, reflectors


def timed(fn, repeats=6):
    fn()
    torch.cuda.synchronize()
    samples = []
    for _ in range(repeats):
        clear_l2_cache()
        begin = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        begin.record()
        result = fn()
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
        (dynamic > 1.0e3)
        & (dynamic < 1.0e6)
        & (ratio.abs() < 0.5)
    )
    exact = ~(dense | repeated)
    for label, matrix in (
        ("whole60", data), ("exact35", data[exact].contiguous())
    ):
        band, _ = sub.dense_to_band32(
            matrix, precision="tf32x3", save_panels=False
        )
        reference = None
        for cluster in (8, 84, 16):
            try:
                median, samples = timed(
                    lambda b=band, c=cluster: reduce(b, c)
                )
                # Tridiagonality is a cheap structural sanity check
                # independent of eigenvector accuracy.
                output, _ = reduce(band, cluster)
                rows = torch.arange(1024, device=data.device)[:, None]
                cols = torch.arange(1024, device=data.device)[None, :]
                outside = output.masked_select((rows - cols).abs() > 1)
                if reference is None:
                    reference = output
                    difference = 0.0
                else:
                    difference = (output - reference).abs().amax().item()
                print(
                    f"{label:8s} cluster={cluster:2d} median={median:.4f} "
                    f"samples={samples} outside_max={outside.abs().amax().item():.3g} "
                    f"maxdiff={difference:.3g}"
                )
            except RuntimeError as error:
                print(f"{label:8s} cluster={cluster:2d} failed={error}")


if __name__ == "__main__":
    main()
