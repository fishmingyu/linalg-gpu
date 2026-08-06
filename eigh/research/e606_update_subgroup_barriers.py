"""E606: independent named barriers for E549 safe-quad update groups."""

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
from research.b200_band32_safe_quad import safe_source
from research.e594_band63_chase1024 import common_band, exact_input
from research.e605_chain_named_barrier_parent import pairs


NAME = "research_e606_band32_n1024_update_subgroup_barriers"
ORIGINAL = sub._e549_band32_to_tridiagonal_n1024


def source() -> str:
    result = safe_source(NAME, quad=True)
    kernel_marker = (
        'extern "C" __global__ __cluster_dims__(4, 1, 1) '
        + f"void {NAME}"
    )
    helper = (
        "static __device__ __forceinline__ void update_sync(\n"
        "    bool quad, int subgroup) {\n"
        "  if (quad)\n"
        "    asm volatile(\"bar.sync %0, 256;\" :: \"r\"(subgroup + 1) "
        ": \"memory\");\n"
        "  else\n"
        "    __syncthreads();\n"
        "}\n\n"
    )
    result = result.replace(kernel_marker, helper + kernel_marker, 1)
    update_start = result.index(
        "        for (int block_wave = rank; block_wave < block_count;"
    )
    update_end = result.rindex("        cluster.sync();")
    update = result[update_start:update_end]
    if update.count("__syncthreads();") != 7:
        raise RuntimeError(
            f"expected seven update barriers, got {update.count('__syncthreads();')}"
        )
    update = update.replace(
        "__syncthreads();", "update_sync(quad, subgroup);"
    )
    return result[:update_start] + update + result[update_end:]


@cache
def kernel() -> sub.CUDAKernel:
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source(), NAME), NAME)


@torch.no_grad()
def chase(matrix: torch.Tensor):
    output = matrix.clone()
    reflectors = torch.empty(
        (matrix.shape[0], 1024, 32, 64),
        device=matrix.device,
        dtype=torch.float32,
    )
    kernel().launch(
        (matrix.shape[0] * 4, 1, 1),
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
    if stage["paired_saving_median_ms"] < 0.25:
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
