"""E598: decompose the fused E549 n1024 B32 chase critical path."""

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


@cache
def kernel(kind: str) -> sub.CUDAKernel:
    name = f"research_e598_n1024_chase_{kind}"
    source = safe_source(name, quad=True)
    chain_start = source.index(
        "        // Generate v_0 directly from the target band column."
    )
    prefix_marker = "        // Only rank 0 owns the prefix row/column.\n"
    prefix_start = source.index(prefix_marker, chain_start)
    chain_barrier = source.rfind(
        "        cluster.sync();\n\n", chain_start, prefix_start
    )
    if chain_barrier < 0:
        raise RuntimeError("chain barrier not found")
    final_barrier = source.rindex("        cluster.sync();")

    if kind in ("update_only", "barrier_only"):
        # Initialize the shared reflector array once.  The update-only kernel
        # executes the complete memory/arithmetic schedule with zero vectors;
        # it intentionally omits all per-column reflector-chain work.
        outer = (
            "    for (int output_column = 0; "
            "output_column < n - 2; ++output_column) {"
        )
        initialization = (
            "    for (int index = tid; index < max_blocks * storage_band; "
            "index += blockDim.x)\n"
            "        ((float*)vectors)[index] = 0.0f;\n"
            "    __syncthreads();\n\n"
        )
        source = source.replace(outer, initialization + outer, 1)
        # Recompute locations after insertion.
        chain_start = source.index(
            "        // Generate v_0 directly from the target band column."
        )
        prefix_start = source.index(prefix_marker, chain_start)
        chain_barrier = source.rfind(
            "        cluster.sync();\n\n", chain_start, prefix_start
        )
        source = source[:chain_start] + source[chain_barrier:]

    if kind in ("chain_only", "barrier_only"):
        prefix_start = source.index(prefix_marker)
        final_barrier = source.rindex("        cluster.sync();")
        source = source[:prefix_start] + source[final_barrier:]
    elif kind not in ("full", "update_only"):
        raise ValueError(kind)

    return sub.CUDAKernel(sub._fast_nvrtc_compile(source, name), name)


@torch.no_grad()
def run(matrix: torch.Tensor, kind: str):
    output = matrix.clone()
    reflectors = torch.empty(
        (matrix.shape[0], 1024, 32, 64),
        device=matrix.device,
        dtype=torch.float32,
    )
    kernel(kind).launch(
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
    result = function()
    end.record()
    end.synchronize()
    elapsed = float(begin.elapsed_time(end))
    del result
    return elapsed


@torch.no_grad()
def main() -> None:
    band = common_band(exact_input())
    for batch in (1, 31):
        local = band[:batch].contiguous()
        for kind in ("barrier_only", "chain_only", "update_only", "full"):
            for _ in range(3):
                run(local, kind)
            samples = [timed(lambda: run(local, kind)) for _ in range(12)]
            print(
                {
                    "batch": batch,
                    "kind": kind,
                    "median_ms": statistics.median(samples),
                    "minimum_ms": min(samples),
                    "samples_ms": samples,
                },
                flush=True,
            )


if __name__ == "__main__":
    main()
