"""E605: replace E549 chain CTA barriers with an explicit named barrier."""

from __future__ import annotations

import contextlib
from functools import cache
from pathlib import Path
import statistics
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import submission as sub
from reference import check_implementation, generate_input
from research.b200_band32_safe_quad import safe_source
from research.e594_band63_chase1024 import common_band, exact_input
from utils import clear_l2_cache


NAME = "research_e605_band32_n1024_chain_named_barrier"
ORIGINAL = sub._e549_band32_to_tridiagonal_n1024


def source() -> str:
    result = safe_source(NAME, quad=True)
    kernel_marker = (
        'extern "C" __global__ __cluster_dims__(4, 1, 1) '
        + f"void {NAME}"
    )
    helper = (
        "static __device__ __forceinline__ void chain_sync() {\n"
        "  asm volatile(\"bar.sync 1, 1024;\" ::: \"memory\");\n"
        "}\n\n"
    )
    result = result.replace(kernel_marker, helper + kernel_marker, 1)
    chain_start = result.index(
        "        // Generate v_0 directly from the target band column."
    )
    prefix_start = result.index(
        "        // Only rank 0 owns the prefix row/column.\n", chain_start
    )
    chain_barrier = result.rfind(
        "        cluster.sync();\n\n", chain_start, prefix_start
    )
    chain = result[chain_start:chain_barrier]
    if chain.count("__syncthreads();") != 3:
        raise RuntimeError("chain barrier structure changed")
    chain = chain.replace("__syncthreads();", "chain_sync();")
    return result[:chain_start] + chain + result[chain_barrier:]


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


def pairs(production, candidate, count: int):
    for function in (production, candidate, candidate, production):
        function()
    samples = {False: [], True: []}
    savings = []
    for index in range(count):
        order = ((False, production), (True, candidate)) if index % 2 == 0 \
            else ((True, candidate), (False, production))
        row = {}
        for enabled, function in order:
            row[enabled] = timed(function)
            samples[enabled].append(row[enabled])
        savings.append(row[False] - row[True])
    return {
        "production_median_ms": statistics.median(samples[False]),
        "candidate_median_ms": statistics.median(samples[True]),
        "paired_saving_median_ms": statistics.median(savings),
        "candidate_faster": sum(value > 0.0 for value in savings),
        "pairs": count,
        "production_samples_ms": samples[False],
        "candidate_samples_ms": samples[True],
        "paired_savings_ms": savings,
    }


@torch.no_grad()
def main() -> None:
    data = generate_input(60, 1024, 2, 770044, "mixed")
    exact = exact_input()
    band = common_band(exact)
    reference = ORIGINAL(band)
    stability = []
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
        stability.append(row)
        print("stability", row, flush=True)
    if not all(
        row["tridiagonal_bitwise"] and row["reflectors_bitwise"]
        for row in stability
    ):
        raise SystemExit("stage is not bitwise stable")
    stage = pairs(lambda: ORIGINAL(band), lambda: chase(band), 24)
    print("stage_timing", stage, flush=True)
    production_output = parent(data, False)
    candidate_output = parent(data, True)
    checks = {
        "production": check_implementation(data, production_output),
        "candidate": check_implementation(data, candidate_output),
    }
    print("checks", checks, flush=True)
    parent_timing = pairs(
        lambda: parent(data, False), lambda: parent(data, True), 32
    )
    print("parent_timing", parent_timing, flush=True)


if __name__ == "__main__":
    main()
