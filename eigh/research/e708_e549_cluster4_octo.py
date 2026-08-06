"""Screen eight 4-warp spatial owners per CTA in the cluster4 n1024 chase."""

from __future__ import annotations

import functools
import json

import torch

import submission as sub
from reference import generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.e707_e549_cluster8_quad import (
    EXPECTED_HASH,
    ORIGINAL,
    ROOT,
    common_band,
    exact_mask,
    paired,
    source_hash,
)


NAME = "e708_e549_band32_n1024_cluster4_octo"


def candidate_source():
    source = (
        sub._e184_n512_cluster2_source()
        .replace("constexpr int n = 512;", "constexpr int n = 1024;")
        .replace("constexpr int max_blocks = 16;", "constexpr int max_blocks = 32;")
        .replace("__cluster_dims__(2, 1, 1)", "__cluster_dims__(4, 1, 1)")
        .replace("const int batch = blockIdx.x >> 1;", "const int batch = blockIdx.x / 4;")
        .replace("block += 2", "block += 4")
        .replace(sub._E184_N512_CLUSTER2_NAME, NAME)
    )
    marker = "        // Only rank 0 owns the prefix row/column.\n"
    if source.count(marker) != 1:
        raise RuntimeError("reflector/update marker changed")
    source = source.replace(marker, "        cluster.sync();\n\n" + marker, 1)
    source = source.replace(
        "__shared__ float left_projection[storage_band];",
        "__shared__ float left_projection[8][storage_band];",
    ).replace(
        "__shared__ float right_projection[storage_band];",
        "__shared__ float right_projection[8][storage_band];",
    ).replace(
        "__shared__ float scalar;", "__shared__ float scalar[8];"
    )
    header = "        for (int block = rank; block < block_count; block += 4) {"
    if source.count(header) != 1:
        raise RuntimeError("owned block loop changed")
    start = source.index(header)
    end = source.rindex("        cluster.sync();")
    segment = source[start:end]
    segment = segment.replace(
        header,
        "        for (int block_wave = rank; block_wave < block_count; "
        "block_wave += (block_wave + 28 < block_count ? 32 : 4)) {\n"
        "            const bool octo = block_wave + 28 < block_count;\n"
        "            const int subgroup = octo ? (warp >> 2) : 0;\n"
        "            const int local_warp = octo ? (warp & 3) : warp;\n"
        "            const int local_warps = octo ? 4 : warps;\n"
        "            const int block = block_wave + subgroup * 4;",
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
    return source[:start] + segment + source[end:]


@functools.cache
def kernel():
    return sub.CUDAKernel(sub._fast_nvrtc_compile(candidate_source(), NAME), NAME)


@torch.no_grad()
def candidate(matrix):
    output = matrix.clone()
    reflectors = torch.empty(
        (matrix.shape[0], 1024, 32, 64), device=matrix.device, dtype=torch.float32
    )
    kernel().launch(
        (matrix.shape[0] * 4, 1, 1), (1024, 1, 1), (output, reflectors)
    )
    return output, reflectors


@torch.no_grad()
def main():
    if source_hash() != EXPECTED_HASH:
        raise RuntimeError(source_hash())
    matrix = generate_input(60, 1024, 2, benchmark_input_seed(770002), "mixed")
    exact = matrix[exact_mask(matrix)].contiguous()
    band, native = common_band(exact)
    old, new = ORIGINAL(band), candidate(band)
    torch.cuda.synchronize()
    difference = {
        "tridiagonal_bitwise": bool(torch.equal(old[0], new[0])),
        "reflectors_bitwise": bool(torch.equal(old[1], new[1])),
        "tridiagonal_max_abs": float((old[0]-new[0]).abs().amax().item()),
        "reflectors_max_abs": float((old[1]-new[1]).abs().amax().item()),
    }
    timing = paired(lambda: ORIGINAL(band), lambda: candidate(band))
    expand = bool(
        difference["tridiagonal_bitwise"] and difference["reflectors_bitwise"]
        and timing["saving_median_ms"] >= 1.0 and timing["wins"] >= 20
    )
    result = {
        "experiment": "E708 n1024 cluster4 octo B32 chase",
        "source_hash": source_hash(), "exact_count": exact.shape[0],
        "native_count": int(native.sum().item()), "difference": difference,
        "stage24": timing, "decision": "EXPAND" if expand else "NO_GO",
    }
    print(json.dumps(result, indent=2), flush=True)
    (ROOT / "results/e708_e549_cluster4_octo.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
