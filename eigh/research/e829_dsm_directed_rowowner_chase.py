"""E829 final prototype: directed band129 state with contiguous row owners."""

from __future__ import annotations

import functools
import json
from pathlib import Path
import statistics
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import submission as sub
from research import b200_band32_safe_quad as quad
from research import e829_dsm_resident_band_chase as base
from reference import generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


OUTPUT = ROOT / "results/e829_dsm_directed_rowowner_chase.json"
LOG = ROOT / "results/e829_dsm_directed_rowowner_chase.log"
NAME = "e829_band32_n1024_cluster4_dsm_directed_rowowner"
STRIDE = 129
SHARED_BYTES = 256 * STRIDE * 4
PAIRS = 16


PROXY = r'''
struct E829DirectedRef {
  float* pointer;
  __device__ __forceinline__ operator float() const { return *pointer; }
  __device__ __forceinline__ E829DirectedRef operator=(float value) {
    *pointer = value;
    return *this;
  }
  __device__ __forceinline__ E829DirectedRef operator-=(float value) {
    *pointer = *pointer - value;
    return *this;
  }
};

struct E829DirectedBand {
  float* state0;
  float* state1;
  float* state2;
  float* state3;
  long long matrix_base;
  __device__ __forceinline__ E829DirectedRef operator[](long long index) const {
    constexpr int N = 1024;
    constexpr int ROWS = 256;
    constexpr int STRIDE = 129;
    long long local = index - matrix_base;
    const int row = int(local / N);
    const int column = int(local - (long long)row * N);
    const int owner = row / ROWS;
    const int offset = (row - owner * ROWS) * STRIDE + (column - row + 64);
    float* base = owner == 0 ? state0 : owner == 1 ? state1
        : owner == 2 ? state2 : state3;
    return {base + offset};
  }
};
'''


def source():
    text = quad.safe_source(NAME, quad=True)
    namespace = "namespace cg = cooperative_groups;\n"
    text = text.replace(namespace, namespace + PROXY + "\n", 1)
    text = text.replace(
        "    float* __restrict__ matrices,",
        "    float* __restrict__ global_matrices,",
        1,
    )
    scratch = "    __shared__ float scalar[4];\n"
    setup = r'''
    extern __shared__ float e829_local_state[];
    for (int index = tid; index < 256 * 129; index += blockDim.x) {
        const int local_row = index / 129;
        const int slot = index - local_row * 129;
        const int row = rank * 256 + local_row;
        const int column = row + slot - 64;
        e829_local_state[index] = (column >= 0 && column < n)
            ? global_matrices[matrix_base + (long long)row * n + column]
            : 0.0f;
    }
    cluster.sync();
    E829DirectedBand matrices{
        cluster.map_shared_rank(e829_local_state, 0),
        cluster.map_shared_rank(e829_local_state, 1),
        cluster.map_shared_rank(e829_local_state, 2),
        cluster.map_shared_rank(e829_local_state, 3),
        matrix_base};
'''
    if text.count(scratch) != 1:
        raise RuntimeError("scratch anchor changed")
    text = text.replace(scratch, scratch + setup, 1)

    prefix = (
        "        // Only rank 0 owns the prefix row/column.\n"
        "        if (rank == 0 && warp == 0) {"
    )
    replacement = (
        "        // The physical-row owner writes the prefix row/column.\n"
        "        if (rank == (output_column >> 8) && warp == 0) {"
    )
    if text.count(prefix) != 1:
        raise RuntimeError("prefix owner anchor changed")
    text = text.replace(prefix, replacement, 1)

    header = (
        "        for (int block_wave = rank; block_wave < block_count; "
        "block_wave += (block_wave + 13 < block_count ? 16 : 4)) {\n"
        "            const bool quad = block_wave + 13 < block_count;\n"
        "            const int subgroup = quad ? (warp >> 3) : 0;\n"
        "            const int local_warp = quad ? (warp & 7) : warp;\n"
        "            const int local_warps = quad ? 8 : warps;\n"
        "            const int block = block_wave + subgroup * 4;"
    )
    owner_header = r'''        int e829_owner_begin = 0;
        if (rank * 256 > first_support)
            e829_owner_begin = (rank * 256 - first_support + 31) / 32;
        int e829_owner_end = 0;
        if ((rank + 1) * 256 > first_support)
            e829_owner_end = min(
                block_count,
                ((rank + 1) * 256 - first_support + 31) / 32);
        e829_owner_begin = min(e829_owner_begin, e829_owner_end);
        for (int block_wave = e829_owner_begin;
             block_wave < e829_owner_end;
             block_wave += (block_wave + 3 < e829_owner_end ? 4 : 1)) {
            const bool quad = block_wave + 3 < e829_owner_end;
            const int subgroup = quad ? (warp >> 3) : 0;
            const int local_warp = quad ? (warp & 7) : warp;
            const int local_warps = quad ? 8 : warps;
            const int block = block_wave + (quad ? subgroup : 0);'''
    if text.count(header) != 1:
        raise RuntimeError("quad owner header changed")
    text = text.replace(header, owner_header, 1)

    tail = "        cluster.sync();\n    }\n}\n"
    if not text.endswith(tail):
        raise RuntimeError("tail changed")
    writeback = r'''
        cluster.sync();
    }
    for (int index = tid; index < 256 * 129; index += blockDim.x) {
        const int local_row = index / 129;
        const int slot = index - local_row * 129;
        const int row = rank * 256 + local_row;
        const int column = row + slot - 64;
        if (column >= 0 && column < n)
            global_matrices[matrix_base + (long long)row * n + column]
                = e829_local_state[index];
    }
}
'''
    return text[:-len(tail)] + writeback


@functools.cache
def kernel():
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source(), NAME), NAME)


@torch.no_grad()
def candidate(matrix):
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
        shared_mem=SHARED_BYTES,
    )
    return output, reflectors


def elapsed(function):
    clear_l2_cache()
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    begin.record(); output = function(); end.record(); end.synchronize()
    value = float(begin.elapsed_time(end)); del output
    return value


@torch.no_grad()
def paired(band):
    old_fn = lambda: sub._e549_band32_to_tridiagonal_n1024(band)
    new_fn = lambda: candidate(band)
    old_fn(); new_fn(); new_fn(); old_fn(); torch.cuda.synchronize()
    old, new, savings = [], [], []
    for index in range(PAIRS):
        order = ((False, old_fn), (True, new_fn))
        if index & 1:
            order = tuple(reversed(order))
        row = {}
        for label, function in order:
            row[label] = elapsed(function)
        old.append(row[False]); new.append(row[True]); savings.append(row[False] - row[True])
        print(
            f"pair={index + 1:02d}/{PAIRS} old={old[-1]:.6f} "
            f"new={new[-1]:.6f} save={savings[-1]:.6f}", flush=True
        )
    return {
        "pairs": PAIRS,
        "production_median_ms": statistics.median(old),
        "candidate_median_ms": statistics.median(new),
        "paired_saving_median_ms": statistics.median(savings),
        "candidate_wins": sum(value > 0 for value in savings),
        "production_samples_ms": old,
        "candidate_samples_ms": new,
        "paired_savings_ms": savings,
    }


@torch.no_grad()
def main():
    base.assert_hash("directed_start")
    env_start = base.environment("directed_start")
    kernel()
    base.assert_hash("directed_after_compile")
    matrix = generate_input(60, 1024, 2, benchmark_input_seed(770002), "mixed")
    exact = matrix[quad.exact_mask(matrix)].contiguous()
    band, native = quad.common_band(exact)
    production = sub._e549_band32_to_tridiagonal_n1024(band)
    candidate_output = candidate(band)
    torch.cuda.synchronize()
    correctness = {
        "matrix": base.compare(production[0], candidate_output[0]),
        "reflectors": base.compare(production[1], candidate_output[1]),
        "production_finite": bool(torch.isfinite(production[0]).all().item()),
        "candidate_finite": bool(torch.isfinite(candidate_output[0]).all().item()),
    }
    timing = paired(band)
    passed = (
        correctness["matrix"]["bitwise_equal"]
        and correctness["reflectors"]["bitwise_equal"]
        and timing["candidate_median_ms"] <= base.TARGET_MS
    )
    result = {
        "experiment": "E829 directed-band row-owner DSM full chase",
        "snapshot_sha256": base.EXPECTED_HASH,
        "environment_start": env_start,
        "layout": {
            "rows_per_cta": 256,
            "directed_band_stride_floats": STRIDE,
            "dynamic_shared_bytes_per_cta": SHARED_BYTES,
            "estimated_total_shared_bytes_per_cta": SHARED_BYTES + 10256,
            "shared_capacity_bytes": env_start["shared_memory_per_block_optin"],
            "update_ownership": "support_start physical 256-row owner; four adjacent local blocks per quad wave",
            "remote_policy": "directed cross/diagonal halo and redundant reflector-chain reads through DSM",
        },
        "stage_correctness": correctness,
        "stage_timing": timing,
        "gate": {"target_ms": base.TARGET_MS, "bitwise_required": True, "passed": passed},
        "continuation": {"performed": False, "reason": "stage bitwise/17.7-ms gate failed"},
        "environment_finish": base.environment("directed_finish"),
        "submission_sha256_at_finish": base.assert_hash("directed_finish"),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    LOG.write_text(f"correctness={correctness}\ntiming={timing}\ngate={result['gate']}\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
