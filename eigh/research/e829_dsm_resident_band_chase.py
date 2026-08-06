"""E829: full n1024 B32 chase with the matrix state resident in cluster DSM.

The production arithmetic, reflector order, barriers, and global reflector
layout are retained.  A proxy maps every full-matrix access to a symmetric
65-float compact row in one of four CTA shared-memory partitions.  The compact
state is loaded once and written once; reflectors remain sequential global
writes.  submission.py is never modified.
"""

from __future__ import annotations

import functools
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import submission as sub
from research import b200_band32_safe_quad as quad
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


EXPECTED_HASH = "504cd8ce463dc221440f521fd96da83f05715e42c236615fe0e5512248796841"
EXPECTED_VISIBLE = "3"
EXPECTED_UUID = "d48750bd-4fd9-e0cc-f722-20f4efab25bf"
OUTPUT = ROOT / "results/e829_dsm_resident_band_chase.json"
LOG = ROOT / "results/e829_dsm_resident_band_chase.log"
NAME = "e829_band32_n1024_cluster4_dsm_resident"
PAIRS = 16
N = 1024
CLUSTER = 4
ROWS_PER_CTA = 256
COMPACT_STRIDE = 65
DYNAMIC_SHARED_BYTES = ROWS_PER_CTA * COMPACT_STRIDE * 4
TARGET_MS = 17.7


def source_hash():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def assert_hash(stage):
    observed = source_hash()
    if observed != EXPECTED_HASH:
        raise RuntimeError(f"source drift at {stage}: {observed}")
    return observed


def environment(stage):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != EXPECTED_VISIBLE:
        raise RuntimeError("physical GPU3 required")
    device = torch.cuda.current_device()
    props = torch.cuda.get_device_properties(device)
    uuid = str(props.uuid).removeprefix("GPU-")
    if uuid != EXPECTED_UUID:
        raise RuntimeError(f"wrong GPU UUID: {uuid}")
    current = int(torch.cuda.current_stream(device).cuda_stream)
    default = int(torch.cuda.default_stream(device).cuda_stream)
    if current != default:
        raise RuntimeError("default stream required")
    text = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid,gpu_uuid,used_memory",
         "--format=csv,noheader,nounits"], text=True
    )
    foreign = []
    for line in text.splitlines():
        fields = [item.strip() for item in line.split(",")]
        if (len(fields) >= 3 and fields[1].removeprefix("GPU-") == uuid
                and int(fields[0]) != os.getpid()):
            foreign.append({"pid": int(fields[0]), "memory_mib": fields[2]})
    if foreign:
        raise RuntimeError(f"foreign GPU3 processes: {foreign}")
    return {
        "stage": stage, "cuda_visible_devices": EXPECTED_VISIBLE,
        "logical_device": device, "name": props.name, "uuid": uuid,
        "multiprocessor_count": props.multi_processor_count,
        "shared_memory_per_block_optin": props.shared_memory_per_block_optin,
        "default_stream_verified": True, "foreign_processes": foreign,
        "source_sha256": source_hash(),
    }


PROXY_SOURCE = r'''
struct E829Ref {
  float* pointer;
  __device__ __forceinline__ operator float() const { return *pointer; }
  __device__ __forceinline__ E829Ref operator=(float value) {
    *pointer = value;
    return *this;
  }
  __device__ __forceinline__ E829Ref operator-=(float value) {
    *pointer = *pointer - value;
    return *this;
  }
};

struct E829Band {
  float* state0;
  float* state1;
  float* state2;
  float* state3;
  long long matrix_base;

  __device__ __forceinline__ E829Ref operator[](long long index) const {
    constexpr int N = 1024;
    constexpr int ROWS = 256;
    constexpr int STRIDE = 65;
    long long local = index - matrix_base;
    int row = int(local / N);
    int column = int(local - (long long)row * N);
    if (row < column) {
      int temporary = row;
      row = column;
      column = temporary;
    }
    const int owner = row / ROWS;
    const int offset = (row - owner * ROWS) * STRIDE + (row - column);
    float* base = owner == 0 ? state0 : owner == 1 ? state1
        : owner == 2 ? state2 : state3;
    return {base + offset};
  }
};
'''


def resident_source():
    source = quad.safe_source(NAME, quad=True)
    include = "namespace cg = cooperative_groups;\n"
    if include not in source:
        raise RuntimeError("cluster namespace anchor missing")
    source = source.replace(include, include + PROXY_SOURCE + "\n", 1)
    old_argument = "    float* __restrict__ matrices,"
    if source.count(old_argument) != 1:
        raise RuntimeError("matrix argument anchor changed")
    source = source.replace(
        old_argument, "    float* __restrict__ global_matrices,", 1
    )
    scratch_anchor = "    __shared__ float scalar[4];\n"
    if source.count(scratch_anchor) != 1:
        raise RuntimeError("shared scratch anchor changed")
    setup = r'''
    extern __shared__ float e829_local_state[];
    for (int index = tid; index < 256 * 65; index += blockDim.x) {
        const int local_row = index / 65;
        const int distance = index - local_row * 65;
        const int row = rank * 256 + local_row;
        const int column = row - distance;
        e829_local_state[index] = column >= 0
            ? global_matrices[matrix_base + (long long)row * n + column]
            : 0.0f;
    }
    cluster.sync();
    E829Band matrices{
        cluster.map_shared_rank(e829_local_state, 0),
        cluster.map_shared_rank(e829_local_state, 1),
        cluster.map_shared_rank(e829_local_state, 2),
        cluster.map_shared_rank(e829_local_state, 3),
        matrix_base};
'''
    source = source.replace(scratch_anchor, scratch_anchor + setup, 1)

    tail = "        cluster.sync();\n    }\n}\n"
    if not source.endswith(tail):
        raise RuntimeError("kernel tail anchor changed")
    writeback = r'''
        cluster.sync();
    }

    // Materialize the compact symmetric state once for the unchanged
    // tridiagonal solver and stage-level comparisons.
    for (int index = tid; index < 256 * 65; index += blockDim.x) {
        const int local_row = index / 65;
        const int distance = index - local_row * 65;
        const int row = rank * 256 + local_row;
        const int column = row - distance;
        if (column >= 0) {
            const float value = e829_local_state[index];
            global_matrices[matrix_base + (long long)row * n + column] = value;
            if (distance != 0)
                global_matrices[matrix_base + (long long)column * n + row] = value;
        }
    }
}
'''
    return source[:-len(tail)] + writeback


@functools.cache
def resident_kernel():
    return sub.CUDAKernel(
        sub._fast_nvrtc_compile(resident_source(), NAME), NAME
    )


@torch.no_grad()
def candidate_chase(matrix):
    output = matrix.clone()
    reflectors = torch.empty(
        (matrix.shape[0], N, 32, 64), device=matrix.device, dtype=torch.float32
    )
    resident_kernel().launch(
        (matrix.shape[0] * CLUSTER, 1, 1),
        (1024, 1, 1),
        (output, reflectors),
        shared_mem=DYNAMIC_SHARED_BYTES,
    )
    return output, reflectors


def compare(left, right):
    difference = (left - right).abs()
    return {
        "bitwise_equal": bool(torch.equal(left, right)),
        "max_abs": float(difference.max().item()),
        "mean_abs": float(difference.mean().item()),
        "different_elements": int((left != right).sum().item()),
        "finite": bool(torch.isfinite(right).all().item()),
    }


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
    new_fn = lambda: candidate_chase(band)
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
    assert_hash("start")
    env_start = environment("start")
    resident_kernel()
    assert_hash("after_compile")
    matrix = generate_input(60, N, 2, benchmark_input_seed(770002), "mixed")
    exact = matrix[quad.exact_mask(matrix)].contiguous()
    band, native = quad.common_band(exact)
    production = sub._e549_band32_to_tridiagonal_n1024(band)
    candidate = candidate_chase(band)
    torch.cuda.synchronize()
    stage_correctness = {
        "matrix": compare(production[0], candidate[0]),
        "reflectors": compare(production[1], candidate[1]),
        "production_symmetry_max_abs": float(
            (production[0] - production[0].mT).abs().max().item()
        ),
        "candidate_symmetry_max_abs": float(
            (candidate[0] - candidate[0].mT).abs().max().item()
        ),
    }
    timing = paired(band)
    passed_stage = (
        stage_correctness["matrix"]["bitwise_equal"]
        and stage_correctness["reflectors"]["bitwise_equal"]
        and timing["candidate_median_ms"] <= TARGET_MS
    )
    continuation = {"performed": False, "reason": "stage bitwise/17.7-ms gate failed"}
    if passed_stage:
        tridiagonal, reflectors = candidate_chase(band)
        vectors, values = sub._e549_tridiag_solve1024(tridiagonal)
        continuation = {
            "performed": True,
            "tridiagonal_finite": bool(torch.isfinite(tridiagonal).all().item()),
            "vectors_finite": bool(torch.isfinite(vectors).all().item()),
            "values_finite": bool(torch.isfinite(values).all().item()),
        }

    compact_state_bytes = N * COMPACT_STRIDE * 4
    active_reflectors = 16832 * 32 * 4 * band.shape[0]
    halo_one_direction = 3 * 32 * COMPACT_STRIDE * 4 * 1022 * band.shape[0]
    result = {
        "experiment": "E829 full cluster4 DSM-resident B32 chase",
        "snapshot_sha256": EXPECTED_HASH,
        "environment_start": env_start,
        "layout": {
            "n": N, "batch": int(band.shape[0]), "cluster_ctas": CLUSTER,
            "threads_per_cta": 1024, "rows_per_cta": ROWS_PER_CTA,
            "compact_stride_floats": COMPACT_STRIDE,
            "dynamic_state_bytes_per_cta": DYNAMIC_SHARED_BYTES,
            "existing_static_scratch_bytes_per_cta": 10256,
            "estimated_total_shared_bytes_per_cta": DYNAMIC_SHARED_BYTES + 10256,
            "compact_state_bytes_per_matrix": compact_state_bytes,
            "global_state_load_plus_store_bytes": compact_state_bytes * 2 * band.shape[0],
            "active_reflector_write_bytes": active_reflectors,
            "halo32_remote_bytes_one_direction_upper_bound": halo_one_direction,
            "halo32_remote_bytes_two_direction_upper_bound": 2 * halo_one_direction,
            "addressing": "fixed lower half-band64; upper reads/writes alias the symmetric lower entry through DSM",
        },
        "roofline": {
            "e825_production_ms": 26.463712,
            "target_ms": TARGET_MS,
            "required_speedup": 26.463712 / TARGET_MS,
            "required_time_reduction_fraction": 1.0 - TARGET_MS / 26.463712,
            "e825_global_load_instruction_bytes": 24163451456,
            "e825_global_store_instruction_bytes": 7806022208,
            "e825_dram_percent_peak": 0.06,
            "e825_fma_instructions": 2088485438,
            "e825_barrier_stall_percent": 36.81,
            "e825_long_scoreboard_stall_percent": 24.35,
            "chain_rank0_floor_ms": 14.68401575088501,
            "update_budget_at_target_ms": TARGET_MS - 14.68401575088501,
            "inferred_current_update_ms": 26.463744163513184 - 14.68401575088501,
            "required_update_reduction_fraction": 1.0 - (TARGET_MS - 14.68401575088501) / (26.463744163513184 - 14.68401575088501),
            "static_decision": "traffic bytes alone do not disprove the target; full proxy prototype required",
        },
        "stage_correctness": stage_correctness,
        "stage_timing": timing,
        "gate": {
            "target_ms": TARGET_MS,
            "bitwise_required": True,
            "passed": passed_stage,
        },
        "continuation": continuation,
        "environment_finish": environment("finish"),
        "submission_sha256_at_finish": assert_hash("finish"),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    LOG.write_text(
        f"stage_correctness={stage_correctness}\ntiming={timing}\n"
        f"gate={result['gate']}\ncontinuation={continuation}\n"
    )
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
