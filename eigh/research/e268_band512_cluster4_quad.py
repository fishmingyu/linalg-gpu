"""Cluster4 n512 chase with four independent block updates per CTA."""

from __future__ import annotations

from contextlib import contextmanager
from functools import lru_cache
import statistics

import torch

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


NAME = "research_n512_band32_cluster4_quad_block"


def source_code() -> str:
    source = (
        sub._e150_n352_cluster2_source()
        .replace("constexpr int n = 352;", "constexpr int n = 512;")
        .replace("constexpr int max_blocks = 11;", "constexpr int max_blocks = 16;")
        .replace("__cluster_dims__(2, 1, 1)", "__cluster_dims__(4, 1, 1)")
        .replace("const int batch = blockIdx.x >> 1;", "const int batch = blockIdx.x >> 2;")
        .replace("block += 2", "block += 4")
        .replace(sub._E150_N352_CLUSTER2_NAME, NAME)
    )
    source = source.replace(
        "__shared__ float left_projection[storage_band];",
        "__shared__ float left_projection[4][storage_band];",
    ).replace(
        "__shared__ float right_projection[storage_band];",
        "__shared__ float right_projection[4][storage_band];",
    ).replace(
        "__shared__ float scalar;",
        "__shared__ float scalar[4];",
    )

    header = "        for (int block = rank; block < block_count; block += 4) {"
    start = source.index(header)
    end = source.rindex("        cluster.sync();")
    serial = source[start:end]

    quad = serial.replace(
        header,
        "        if (rank + 13 < block_count) {\n"
        "            const int subgroup = warp >> 2;\n"
        "            const int local_warp = warp & 3;\n"
        "            const int local_warps = 4;\n"
        "            const int block = rank + subgroup * 4;",
        1,
    )
    quad = quad.replace(
        "for (int row = warp; row < length; row += warps)",
        "for (int row = local_warp; row < length; row += local_warps)",
    ).replace(
        "for (int row = warp; row < next_length; row += warps)",
        "for (int row = local_warp; row < next_length; row += local_warps)",
    ).replace(
        "if (warp == 0)", "if (local_warp == 0)"
    ).replace(
        "right_projection[", "right_projection[subgroup]["
    ).replace(
        "left_projection[", "left_projection[subgroup]["
    ).replace(
        "if (lane == 0) scalar = projection;",
        "if (lane == 0) scalar[subgroup] = projection;",
    ).replace(
        "const float diagonal_scalar = scalar;",
        "const float diagonal_scalar = scalar[subgroup];",
    ).replace(
        "if (lane == 0) scalar = cross;",
        "if (lane == 0) scalar[subgroup] = cross;",
    ).replace(
        "const float cross_scalar = scalar;",
        "const float cross_scalar = scalar[subgroup];",
    )

    serial = serial.replace(
        "right_projection[", "right_projection[0]["
    ).replace(
        "left_projection[", "left_projection[0]["
    ).replace(
        "if (lane == 0) scalar = projection;",
        "if (lane == 0) scalar[0] = projection;",
    ).replace(
        "const float diagonal_scalar = scalar;",
        "const float diagonal_scalar = scalar[0];",
    ).replace(
        "if (lane == 0) scalar = cross;",
        "if (lane == 0) scalar[0] = cross;",
    ).replace(
        "const float cross_scalar = scalar;",
        "const float cross_scalar = scalar[0];",
    )
    replacement = quad.rstrip() + " else {\n" + serial + "        }\n"
    return source[:start] + replacement + source[end:]


@lru_cache(maxsize=1)
def kernel():
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source_code(), NAME), NAME)


@torch.no_grad()
def reduce_quad(matrix: torch.Tensor):
    output = matrix.clone()
    reflectors = torch.empty(
        (matrix.shape[0], 512, 16, 64),
        device=matrix.device,
        dtype=torch.float32,
    )
    kernel().launch(
        (matrix.shape[0] * 4, 1, 1),
        (512, 1, 1),
        (output, reflectors),
    )
    return output, reflectors


@contextmanager
def policy(candidate: bool):
    original = sub._e214_band32_to_tridiagonal_n512
    if candidate:
        sub._e214_band32_to_tridiagonal_n512 = reduce_quad
    try:
        yield
    finally:
        sub._e214_band32_to_tridiagonal_n512 = original


def timed(function, repeats=9, warmup=2):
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
def main() -> None:
    data = generate_input(
        640, 512, 2, benchmark_input_seed(770001), "mixed"
    )
    band = data[sub.mixed_profile_masks(data)["band"]].contiguous()
    base_ms, base_samples, base = timed(
        lambda: sub._e214_band32_to_tridiagonal_n512(band)
    )
    quad_ms, quad_samples, quad = timed(lambda: reduce_quad(band))
    delta = float((base[0] - quad[0]).abs().amax())
    print(
        f"band_count={band.shape[0]} base_ms={base_ms:.6f} samples={base_samples}",
        flush=True,
    )
    print(
        f"quad_ms={quad_ms:.6f} speedup={base_ms / quad_ms:.4f} "
        f"tri_delta={delta:.3g} samples={quad_samples}",
        flush=True,
    )
    for name, candidate in (("baseline", False), ("quad", True)):
        with policy(candidate):
            ms, samples, output = timed(lambda: sub.custom_kernel(data), repeats=7)
        good, message = check_implementation(data, output)
        print(
            f"parent={name:8s} median_ms={ms:.6f} samples={samples} "
            f"correct={good} {message}",
            flush=True,
        )


if __name__ == "__main__":
    main()
