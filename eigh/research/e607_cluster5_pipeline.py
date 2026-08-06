"""E607: one producer plus four subgrouped consumers in a five-CTA cluster."""

from __future__ import annotations

import contextlib
from functools import cache
from pathlib import Path
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import submission as sub
from reference import check_implementation, generate_input
import research.b200_band32_dsm_pipeline as pipeline
from research.e594_band63_chase1024 import common_band, exact_input
from research.e605_chain_named_barrier_parent import pairs


NAME = "research_e607_band32_n1024_cluster5_pipeline"
ORIGINAL = sub._e549_band32_to_tridiagonal_n1024


def source() -> str:
    result = pipeline.pipeline_source().replace(pipeline.KERNEL_NAME, NAME)
    result = result.replace(
        "__cluster_dims__(4, 1, 1)", "__cluster_dims__(5, 1, 1)"
    ).replace(
        "const int batch = blockIdx.x / 4;",
        "const int batch = blockIdx.x / 5;",
    ).replace(
        "1 + completed % 3", "1 + completed % 4"
    ).replace(
        "1 + block % 3", "1 + block % 4"
    )

    result = result.replace(
        "__shared__ float left_projection[storage_band];",
        "__shared__ float left_projection[4][storage_band];",
    ).replace(
        "__shared__ float right_projection[storage_band];",
        "__shared__ float right_projection[4][storage_band];",
    ).replace(
        "__shared__ float scalar;",
        "__shared__ float scalar[4];",
    )
    kernel_marker = (
        'extern "C" __global__ __cluster_dims__(5, 1, 1) void ' + NAME
    )
    helper = (
        "static __device__ __forceinline__ void consumer_group_sync(\n"
        "    int subgroup) {\n"
        "  asm volatile(\"bar.sync %0, 256;\"\n"
        "               :: \"r\"(subgroup + 1) : \"memory\");\n"
        "}\n\n"
    )
    if result.count(kernel_marker) != 1:
        raise RuntimeError("cluster5 kernel marker changed")
    result = result.replace(kernel_marker, helper + kernel_marker, 1)

    header = (
        "        if (rank != 0) {\n"
        "        for (int block = rank - 1; block < block_count; block += 3) {"
    )
    begin = result.index(header)
    end = result.rindex("        cluster.sync();")
    update = result[begin:end]
    replacement = (
        "        if (rank != 0) {\n"
        "        const int subgroup = warp >> 3;\n"
        "        const int local_warp = warp & 7;\n"
        "        const int local_warps = 8;\n"
        "        const int local_tid = local_warp * 32 + lane;\n"
        "        for (int block = rank - 1 + subgroup * 4;\n"
        "             block < block_count; block += 16) {"
    )
    update = update.replace(header, replacement, 1)
    update = update.replace(
        "if (tid == 0) {\n"
        "                const cuda::std::uint32_t phase",
        "if (local_warp == 0 && lane == 0) {\n"
        "                const cuda::std::uint32_t phase",
        1,
    ).replace(
        "for (int i = tid; i < storage_band; i += blockDim.x)",
        "for (int i = local_tid; i < storage_band; i += 256)",
        1,
    )
    if update.count("__syncthreads();") != 9:
        raise RuntimeError(
            f"expected nine consumer barriers, got {update.count('__syncthreads();')}"
        )
    update = update.replace(
        "__syncthreads();", "consumer_group_sync(subgroup);"
    ).replace(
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
    return result[:begin] + update + result[end:]


@cache
def kernel() -> sub.CUDAKernel:
    result = sub.CUDAKernel(sub._fast_nvrtc_compile(source(), NAME), NAME)
    return result


@torch.no_grad()
def chase(matrix: torch.Tensor):
    output = matrix.clone()
    reflectors = torch.empty(
        (matrix.shape[0], 1024, 32, 64),
        device=matrix.device,
        dtype=torch.float32,
    )
    kernel().launch(
        (matrix.shape[0] * 5, 1, 1),
        (1024, 1, 1),
        (output, reflectors),
    )
    return output, reflectors


@contextlib.contextmanager
def patched(enabled: bool):
    sub._e549_band32_to_tridiagonal_n1024 = chase if enabled else ORIGINAL
    try:
        yield
    finally:
        sub._e549_band32_to_tridiagonal_n1024 = ORIGINAL


@torch.no_grad()
def parent(data: torch.Tensor, enabled: bool):
    with patched(enabled):
        return sub.custom_kernel(data)


@torch.no_grad()
def main() -> None:
    data = generate_input(60, 1024, 2, 770044, "mixed")
    band = common_band(exact_input())
    reference = ORIGINAL(band)
    for trial in range(12):
        candidate = chase(band)
        torch.cuda.synchronize()
        row = {
            "trial": trial,
            "tridiagonal_bitwise": torch.equal(candidate[0], reference[0]),
            "reflectors_bitwise": torch.equal(candidate[1], reference[1]),
            "tridiagonal_max_abs": float(
                (candidate[0] - reference[0]).abs().max()
            ),
            "reflectors_max_abs": float(
                (candidate[1] - reference[1]).abs().max()
            ),
        }
        print("stability", row, flush=True)
        if not row["tridiagonal_bitwise"] or not row["reflectors_bitwise"]:
            raise SystemExit("stage is not bitwise stable")
    stage = pairs(lambda: ORIGINAL(band), lambda: chase(band), 24)
    print("stage_timing", stage, flush=True)
    if stage["paired_saving_median_ms"] < 0.5:
        print("decision REJECT_BELOW_STAGE_GATE", flush=True)
        return
    production_output = parent(data, False)
    candidate_output = parent(data, True)
    print(
        "checks",
        {"production": check_implementation(data, production_output),
         "candidate": check_implementation(data, candidate_output)},
        flush=True,
    )
    print(
        "parent_timing",
        pairs(lambda: parent(data, False), lambda: parent(data, True), 32),
        flush=True,
    )


if __name__ == "__main__":
    main()
