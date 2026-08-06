"""Four-CTA/four-subgroup mapping for the n512 B32 bulge chase."""

from __future__ import annotations

from functools import lru_cache

import torch

import submission as sub


NAME = "e401_band32_n512_cluster4_group4"


def source() -> str:
    code = (
        sub._e184_n512_cluster2_source()
        .replace("__cluster_dims__(2, 1, 1)", "__cluster_dims__(4, 1, 1)")
        .replace(
            "const int batch = blockIdx.x >> 1;",
            "const int batch = blockIdx.x >> 2;",
        )
        .replace(sub._E184_N512_CLUSTER2_NAME, NAME)
    )
    code = code.replace(
        "__shared__ float left_projection[storage_band];",
        "__shared__ float left_projection[4][storage_band];",
    ).replace(
        "__shared__ float right_projection[storage_band];",
        "__shared__ float right_projection[4][storage_band];",
    ).replace(
        "__shared__ float scalar;",
        "__shared__ float scalar[4];",
    )
    header = "        for (int block = rank; block < block_count; block += 2) {"
    begin = code.index(header)
    end = code.rindex("        cluster.sync();")
    segment = code[begin:end]
    segment = segment.replace(
        header,
        "        for (int block_wave = rank; block_wave < block_count;) {\n"
        "            const int remaining_groups =\n"
        "                (block_count - 1 - block_wave) / 4 + 1;\n"
        "            const int groups = remaining_groups >= 4 ? 4\n"
        "                : (remaining_groups >= 2 ? 2 : 1);\n"
        "            const int local_warps = warps / groups;\n"
        "            const int subgroup = warp / local_warps;\n"
        "            const int local_warp = warp - subgroup * local_warps;\n"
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
    # Different subgroups may own the final block in the same CTA.  The base
    # kernel can `continue` because every warp owns one block; doing so here
    # would make only one subgroup skip later CTA barriers.  Predicate the
    # tail action and give a final block next_length=0 instead, so all warps
    # traverse the same barrier sequence.
    special_begin = segment.index(
        "            if (block + 1 >= block_count) {"
    )
    next_begin = segment.index(
        "            const int next_start = support_start + bandwidth;",
        special_begin,
    )
    next_end = segment.index("\n", segment.index(
        "            const int next_length", next_begin
    )) + 1
    predicated_tail = r'''            const bool has_next = block + 1 < block_count;
            if (!has_next) {
                const int tail_start = support_start + length;
                if (tail_start < n && local_warp == 0) {
                    float dot = 0.0f;
                    for (int j = lane; j < length; j += 32) {
                        dot += matrices[matrix_base
                            + (long long)tail_start * n
                            + support_start + j] * vectors[block][j];
                    }
                    dot = warp_sum(dot);
                    dot = __shfl_sync(0xffffffffu, dot, 0);
                    for (int j = lane; j < length; j += 32) {
                        const float updated = matrices[matrix_base
                            + (long long)tail_start * n
                            + support_start + j]
                            - 2.0f * dot * vectors[block][j];
                        matrices[matrix_base + (long long)tail_start * n
                            + support_start + j] = updated;
                        matrices[matrix_base
                            + (long long)(support_start + j) * n
                            + tail_start] = updated;
                    }
                }
            }
            __syncthreads();
            const int next_start = support_start + bandwidth;
            const int next_length = has_next
                ? min(bandwidth, n - next_start) : 0;
'''
    segment = (
        segment[:special_begin] + predicated_tail + segment[next_end:]
    )
    close = segment.rfind("        }")
    if close < 0:
        raise RuntimeError("cluster loop close changed")
    segment = (
        segment[:close]
        + "            block_wave += groups * 4;\n"
        + segment[close:]
    )
    return code[:begin] + segment + code[end:]


@lru_cache(maxsize=1)
def kernel():
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source(), NAME), NAME)


@torch.no_grad()
def reduce(matrix: torch.Tensor):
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
