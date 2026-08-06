"""E604: FP32-bitwise reflector chain with smaller named-barrier groups."""

from __future__ import annotations

from functools import cache
from pathlib import Path
import statistics
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import submission as sub
from research.b200_band32_safe_quad import safe_source
from research.e594_band63_chase1024 import common_band, exact_input
from utils import clear_l2_cache


def candidate_source(active_warps: int, name: str) -> str:
    source = safe_source(name, quad=True)
    kernel_marker = (
        'extern "C" __global__ __cluster_dims__(4, 1, 1) '
        + f"void {name}"
    )
    helper = (
        "static __device__ __forceinline__ void chain_sync() {\n"
        f"  asm volatile(\"bar.sync 1, {active_warps * 32};\" "
        "::: \"memory\");\n"
        "}\n\n"
    )
    source = source.replace(kernel_marker, helper + kernel_marker, 1)
    chain_start = source.index(
        "        // Generate v_0 directly from the target band column."
    )
    prefix_marker = "        // Only rank 0 owns the prefix row/column.\n"
    prefix_start = source.index(prefix_marker, chain_start)
    chain_barrier = source.rfind(
        "        cluster.sync();\n\n", chain_start, prefix_start
    )
    chain = source[chain_start:chain_barrier]
    if chain.count("__syncthreads();") != 3:
        raise RuntimeError("chain barrier structure changed")
    chain = chain.replace("__syncthreads();", "chain_sync();")
    chain = chain.replace(
        "for (int row = warp; row < length; row += warps)",
        f"for (int row = warp; row < length; row += {active_warps})",
    )
    chain = (
        f"        if (warp < {active_warps}) {{\n"
        + chain
        + "        }\n"
    )
    source = source[:chain_start] + chain + source[chain_barrier:]

    # The benchmark is chain-only: omit prefix and tile updates while
    # retaining the uniform column-final cluster barrier.
    prefix_start = source.index(prefix_marker)
    final_barrier = source.rindex("        cluster.sync();")
    return source[:prefix_start] + source[final_barrier:]


@cache
def kernel(active_warps: int) -> sub.CUDAKernel:
    name = f"research_e604_chain_w{active_warps}"
    source = candidate_source(active_warps, name)
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source, name), name)


@torch.no_grad()
def chain(matrix: torch.Tensor, active_warps: int):
    output = matrix.clone()
    reflectors = torch.empty(
        (matrix.shape[0], 1024, 32, 64),
        device=matrix.device,
        dtype=torch.float32,
    )
    kernel(active_warps).launch(
        (matrix.shape[0] * 4, 1, 1),
        (1024, 1, 1),
        (output, reflectors),
    )
    return output, reflectors


def timed(function) -> float:
    clear_l2_cache()
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    begin.record()
    output = function()
    end.record()
    end.synchronize()
    elapsed = float(begin.elapsed_time(end))
    del output
    return elapsed


@torch.no_grad()
def main() -> None:
    band = common_band(exact_input())
    reference = chain(band[:1].contiguous(), 32)[1]
    for active_warps in (4, 8, 16, 32):
        candidate = chain(band[:1].contiguous(), active_warps)[1]
        first_equal = torch.equal(candidate[:, 0], reference[:, 0])
        first_max = float((candidate[:, 0] - reference[:, 0]).abs().max())
        print(
            {"active_warps": active_warps,
             "first_column_bitwise": bool(first_equal),
             "first_column_max_abs": first_max},
            flush=True,
        )
        for batch in (1, 31):
            local = band[:batch].contiguous()
            for _ in range(3):
                chain(local, active_warps)
            samples = [
                timed(lambda: chain(local, active_warps)) for _ in range(16)
            ]
            print(
                {"active_warps": active_warps, "batch": batch,
                 "median_ms": statistics.median(samples),
                 "minimum_ms": min(samples), "samples_ms": samples},
                flush=True,
            )


if __name__ == "__main__":
    main()
