"""E850: reflector-chain-only cp.async double buffer for mixed512 E214.

E837 proved that the immutable reflector-chain tiles in the n1024 cluster4
chase can overlap global loads with the preceding reduction.  Whole-update
staging regressed the n512 cluster8 route, so this experiment transfers only
the chain pipeline.  Sixteen warps own two 32-wide rows each; no CTA or
cluster barrier is added.  The full mixed512 parent is the promotion metric.
"""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import statistics
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


EXPECTED_HASH = "30db17d927c44e2dd262af591bf25d31fc327351d4e03c0447577b0103b6f1d7"
OUTPUT = ROOT / "results/e850_mixed512_chain_cpasync.json"
NAME = "e850_band32_n512_cluster8_chain_double_buffer"
ORIGINAL_KERNEL_FN = sub._e214_n512_cluster8_kernel
PAIRS = 20
_KERNEL = None


def source_hash() -> str:
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def candidate_source() -> str:
    source = sub._e214_n512_cluster8_source().replace(
        sub._E214_N512_CLUSTER8_NAME, NAME
    )
    anchor = "    __shared__ float scalar[2];\n"
    if source.count(anchor) != 1:
        raise RuntimeError("scalar shared anchor changed")
    source = source.replace(
        anchor,
        anchor + "    __shared__ float chain_tile[2][32][32];\n",
        1,
    )

    header = r'''        // The first column of H_k is all that is needed to create the next
        // bulge: x_{k+1} = A[S_{k+1},S_k] H_k e_0.
        for (int block = 1; block < block_count; ++block) {'''
    replacement = r'''        // The first column of H_k is all that is needed to create the next
        // bulge: x_{k+1} = A[S_{k+1},S_k] H_k e_0.  Sixteen warps stage
        // two rows each, then overlap block b+1 with block b's reduction.
        if (block_count > 1) {
            const int support_start = first_support + bandwidth;
            const int length = min(bandwidth, n - support_start);
            #pragma unroll
            for (int q = 0; q < 2; ++q) {
                const int row = warp + q * warps;
                if (row < length && lane < bandwidth) {
                    const int dst = __cvta_generic_to_shared(
                        &chain_tile[1][row][lane]);
                    const float* src = matrices + matrix_base
                        + (long long)(support_start + row) * n
                        + first_support + lane;
                    asm volatile(
                        "cp.async.ca.shared.global [%0], [%1], 4;"
                        :: "r"(dst), "l"(src));
                }
            }
            asm volatile("cp.async.commit_group;");
        }
        for (int block = 1; block < block_count; ++block) {'''
    if source.count(header) != 1:
        raise RuntimeError("reflector-chain header changed")
    source = source.replace(header, replacement, 1)

    length_anchor = r'''            const int support_start = previous_start + bandwidth;
            const int length = min(bandwidth, n - support_start);
            for (int row = warp; row < length; row += warps) {'''
    prefetch = r'''            const int support_start = previous_start + bandwidth;
            const int length = min(bandwidth, n - support_start);
            if (block + 1 < block_count) {
                const int next_previous = first_support + block * bandwidth;
                const int next_support = next_previous + bandwidth;
                const int next_length = min(bandwidth, n - next_support);
                #pragma unroll
                for (int q = 0; q < 2; ++q) {
                    const int row = warp + q * warps;
                    if (row < next_length && lane < bandwidth) {
                        const int dst = __cvta_generic_to_shared(
                            &chain_tile[(block + 1) & 1][row][lane]);
                        const float* src = matrices + matrix_base
                            + (long long)(next_support + row) * n
                            + next_previous + lane;
                        asm volatile(
                            "cp.async.ca.shared.global [%0], [%1], 4;"
                            :: "r"(dst), "l"(src));
                    }
                }
                asm volatile("cp.async.commit_group;");
                asm volatile("cp.async.wait_group 1;" ::: "memory");
            } else {
                asm volatile("cp.async.wait_group 0;" ::: "memory");
            }
            __syncwarp();
            for (int row = warp; row < length; row += warps) {'''
    if source.count(length_anchor) != 1:
        raise RuntimeError("reflector-chain length anchor changed")
    source = source.replace(length_anchor, prefetch, 1)

    old_load = r'''                    dot += matrices[matrix_base
                        + (long long)(support_start + row) * n
                        + previous_start + j] * h_column;'''
    new_load = r'''                    dot += chain_tile[block & 1][row][j]
                        * h_column;'''
    if source.count(old_load) != 1:
        raise RuntimeError("reflector-chain load anchor changed")
    return source.replace(old_load, new_load, 1)


def candidate_kernel():
    global _KERNEL
    if _KERNEL is None:
        _KERNEL = sub.CUDAKernel(
            sub._fast_nvrtc_compile(candidate_source(), NAME), NAME
        )
    return _KERNEL


@contextmanager
def patched(candidate: bool):
    sub._e214_n512_cluster8_kernel = (
        candidate_kernel if candidate else ORIGINAL_KERNEL_FN
    )
    try:
        yield
    finally:
        sub._e214_n512_cluster8_kernel = ORIGINAL_KERNEL_FN


def matrix() -> torch.Tensor:
    return generate_input(
        640, 512, 2, benchmark_input_seed(770001), "mixed"
    )


@torch.no_grad()
def parent(data: torch.Tensor, candidate: bool):
    with patched(candidate):
        return sub.custom_kernel(data)


def elapsed(function) -> float:
    clear_l2_cache()
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    begin.record()
    output = function()
    end.record()
    end.synchronize()
    del output
    return float(begin.elapsed_time(end))


@torch.no_grad()
def main() -> None:
    observed = source_hash()
    if observed != EXPECTED_HASH:
        raise RuntimeError(f"source drift: {observed}")
    data = matrix()
    production_output = parent(data, False)
    candidate_output = parent(data, True)
    checks = {
        "production": list(check_implementation(data, production_output)),
        "candidate": list(check_implementation(data, candidate_output)),
        "candidate_finite": bool(
            torch.isfinite(candidate_output[0]).all()
            and torch.isfinite(candidate_output[1]).all()
        ),
    }
    if not checks["candidate"][0] or not checks["candidate_finite"]:
        result = {
            "experiment": "E850 mixed512 chain cp.async",
            "source_hash": observed,
            "checks": checks,
            "decision": "NO_GO_CORRECTNESS",
        }
        OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(result, indent=2), flush=True)
        return

    parent(data, False)
    parent(data, True)
    torch.cuda.synchronize()
    samples = {"production": [], "candidate": []}
    savings = []
    for index in range(PAIRS):
        order = (False, True) if index % 2 == 0 else (True, False)
        row = {}
        for is_candidate in order:
            name = "candidate" if is_candidate else "production"
            row[name] = elapsed(lambda c=is_candidate: parent(data, c))
            samples[name].append(row[name])
        saving = row["production"] - row["candidate"]
        savings.append(saving)
        print(
            f"pair={index + 1:02d}/{PAIRS} "
            f"production={row['production']:.6f} "
            f"candidate={row['candidate']:.6f} saving={saving:+.6f}",
            flush=True,
        )
    timing = {
        "pairs": PAIRS,
        "production_median_ms": statistics.median(samples["production"]),
        "candidate_median_ms": statistics.median(samples["candidate"]),
        "paired_saving_median_ms": statistics.median(savings),
        "wins": sum(value > 0 for value in savings),
        "production_samples_ms": samples["production"],
        "candidate_samples_ms": samples["candidate"],
        "paired_savings_ms": savings,
    }
    result = {
        "experiment": "E850 mixed512 chain cp.async",
        "source_hash": observed,
        "checks": checks,
        "timing": timing,
        "decision": (
            "GO" if timing["paired_saving_median_ms"] >= 0.5
            and timing["wins"] >= 15 else "NO_GO_PARENT_BELOW_0P5MS"
        ),
    }
    if source_hash() != observed:
        raise RuntimeError("submission.py changed during experiment")
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
