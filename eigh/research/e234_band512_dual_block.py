"""Warp-specialized two-block update for the cluster8 n512 B32 chase.

Early columns contain up to sixteen independent band blocks, while each CTA
in the production cluster8 kernel processes its two owned blocks serially.
This variant splits the sixteen warps into two eight-warp groups and updates
both blocks concurrently.  Shared projections/scalars are double-buffered;
the exact reflector chain and inter-column cluster barrier are unchanged.
"""

from __future__ import annotations

from functools import lru_cache
import statistics

import torch

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


NAME = "research_n512_band32_cluster8_dual_block"


def dual_block_source():
    source = sub._e214_n512_cluster8_source()
    source = source.replace(
        "__shared__ float left_projection[storage_band];",
        "__shared__ float left_projection[2][storage_band];",
    ).replace(
        "__shared__ float right_projection[storage_band];",
        "__shared__ float right_projection[2][storage_band];",
    ).replace(
        "__shared__ float scalar;",
        "__shared__ float scalar[2];",
    )
    header = (
        "        for (int block = rank; block < block_count; block += 8) {"
    )
    start = source.index(header)
    end = source.rindex("        cluster.sync();")
    segment = source[start:end]
    segment = segment.replace(
        header,
        "        for (int block_wave = rank; block_wave < block_count; "
        "block_wave += (block_wave + 9 < block_count ? 16 : 8)) {\n"
        "            const bool paired = block_wave + 9 < block_count;\n"
        "            const int subgroup = paired && warp >= 8;\n"
        "            const int local_warp = paired ? (warp & 7) : warp;\n"
        "            const int local_warps = paired ? 8 : warps;\n"
        "            const int block = block_wave + subgroup * 8;",
    )
    segment = segment.replace(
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
    # Pair only blocks that both have a following cross tile.  The final
    # block is handled by all sixteen warps in a later loop iteration, making
    # the final-block branch and every CTA barrier uniform across the block.
    source = source[:start] + segment + source[end:]
    source = source.replace(sub._E214_N512_CLUSTER8_NAME, NAME)
    return source


@lru_cache(maxsize=1)
def dual_block_kernel():
    source = dual_block_source()
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source, NAME), NAME)


@torch.no_grad()
def dual_block_reduce(matrix: torch.Tensor):
    output = matrix.clone()
    reflectors = torch.empty(
        (matrix.shape[0], 512, 16, 64),
        device=matrix.device,
        dtype=torch.float32,
    )
    dual_block_kernel().launch(
        (matrix.shape[0] * 8, 1, 1),
        (512, 1, 1),
        (output, reflectors),
    )
    return output, reflectors


def timed(function, repeats=9, warmup=2):
    for _ in range(warmup):
        value = function()
        del value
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
def solve_band(matrix):
    tri, reflectors = dual_block_reduce(matrix)
    count = matrix.shape[0]
    vectors = torch.empty_like(matrix)
    values = torch.empty((count, 512), device=matrix.device)
    workspace = torch.empty_like(matrix)
    sub._e187_mixed_tridiag24_kernel().launch(
        (count, 1, 1),
        (512, 1, 1),
        (tri, vectors, values, workspace),
    )
    vectors = sub._band16_repair_twisted512(
        vectors, values, gap=1.0e-4
    )
    vectors = sub._e095_band32_backtransform(vectors, reflectors)
    return vectors, values


@torch.no_grad()
def main():
    data = generate_input(
        640, 512, 2, benchmark_input_seed(770001), "mixed"
    )
    band = data[sub.mixed_profile_masks(data)["band"]].contiguous()
    baseline_ms, baseline_samples, baseline = timed(
        lambda: sub._e214_band32_to_tridiagonal_n512(band)
    )
    candidate_ms, candidate_samples, candidate = timed(
        lambda: dual_block_reduce(band)
    )
    delta = float((candidate[0] - baseline[0]).abs().amax())
    print(
        f"baseline_ms={baseline_ms:.6f} samples={baseline_samples}",
        flush=True,
    )
    print(
        f"dual_ms={candidate_ms:.6f} speedup={baseline_ms / candidate_ms:.3f} "
        f"tri_delta={delta:.3g} samples={candidate_samples}",
        flush=True,
    )
    full_ms, full_samples, output = timed(lambda: solve_band(band), repeats=5)
    good, message = check_implementation(band, output)
    print(
        f"band_parent_ms={full_ms:.6f} samples={full_samples} "
        f"correct={good} {message}",
        flush=True,
    )


if __name__ == "__main__":
    main()
