"""Rank0 intra-CTA producer/consumer specialization for E549 B32 chase."""

from __future__ import annotations

from contextlib import contextmanager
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
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research import b200_band32_dsm_pipeline as pipeline
from utils import clear_l2_cache


EXPECTED_HASH = "02329dcc41090bca493b76e46867f28d3093ea637adf330a4b9cec0b75631f82"
EXPECTED_GPU_UUID = "98a64eff-8576-c204-4c2a-bd1ded23cc72"
KERNEL_NAME = "e762_e549_cluster4_rank0_warp_specialized"
DECLARED_SEED = 770002
ROTATIONS = (17, 5907, 99173, 20260703)
OUTPUT = ROOT / "results/e762_e549_rank0_warp_specialized.json"
ORIGINAL_CHASE = sub._e549_band32_to_tridiagonal_n1024


def source_hash() -> str:
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def watchdog(stage: str) -> None:
    observed = source_hash()
    if observed != EXPECTED_HASH:
        raise RuntimeError(f"source drift at {stage}: {observed}")


def environment() -> dict:
    watchdog("environment")
    device = torch.cuda.current_device()
    properties = torch.cuda.get_device_properties(device)
    uuid = str(properties.uuid)
    if uuid != EXPECTED_GPU_UUID:
        raise RuntimeError(f"wrong physical GPU: {uuid}")
    current = int(torch.cuda.current_stream(device).cuda_stream)
    default = int(torch.cuda.default_stream(device).cuda_stream)
    if current != default:
        raise RuntimeError("default CUDA stream required")
    text = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-compute-apps=pid,gpu_uuid,used_memory",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    foreign = []
    for line in text.splitlines():
        fields = [part.strip() for part in line.split(",")]
        if (
            len(fields) >= 3
            and fields[1].removeprefix("GPU-") == uuid
            and int(fields[0]) != os.getpid()
        ):
            foreign.append(fields)
    if foreign:
        raise RuntimeError(f"foreign GPU2 processes: {foreign}")
    return {
        "logical_index": device,
        "name": properties.name,
        "uuid": uuid,
        "current_stream": current,
        "default_stream": default,
        "foreign_processes": foreign,
    }


def production_source() -> str:
    source = (
        sub._e184_n512_cluster2_source()
        .replace("constexpr int n = 512;", "constexpr int n = 1024;")
        .replace("constexpr int max_blocks = 16;", "constexpr int max_blocks = 32;")
        .replace("__cluster_dims__(2, 1, 1)", "__cluster_dims__(4, 1, 1)")
        .replace("const int batch = blockIdx.x >> 1;", "const int batch = blockIdx.x / 4;")
        .replace("block += 2", "block += 4")
        .replace(sub._E184_N512_CLUSTER2_NAME, sub._E549_BAND32_N1024_CLUSTER4_NAME)
    )
    marker = "        // Only rank 0 owns the prefix row/column.\n"
    if source.count(marker) != 1:
        raise RuntimeError("production chain/update marker changed")
    source = source.replace(marker, "        cluster.sync();\n\n" + marker, 1)
    source = source.replace(
        "__shared__ float left_projection[storage_band];",
        "__shared__ float left_projection[4][storage_band];",
    ).replace(
        "__shared__ float right_projection[storage_band];",
        "__shared__ float right_projection[4][storage_band];",
    ).replace(
        "__shared__ float scalar;", "__shared__ float scalar[4];"
    )
    header = "        for (int block = rank; block < block_count; block += 4) {"
    if source.count(header) != 1:
        raise RuntimeError("production owned-block loop changed")
    start = source.index(header)
    end = source.rindex("        cluster.sync();")
    segment = source[start:end]
    segment = segment.replace(
        header,
        "        for (int block_wave = rank; block_wave < block_count; "
        "block_wave += (block_wave + 13 < block_count ? 16 : 4)) {\n"
        "            const bool quad = block_wave + 13 < block_count;\n"
        "            const int subgroup = quad ? (warp >> 3) : 0;\n"
        "            const int local_warp = quad ? (warp & 7) : warp;\n"
        "            const int local_warps = quad ? 8 : warps;\n"
        "            const int block = block_wave + subgroup * 4;",
        1,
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


def barrier_audit(source: str) -> dict:
    output = source.index(
        "    for (int output_column = 0; output_column < n - 2; ++output_column) {"
    )
    chain = source.index(
        "        for (int block = 1; block < block_count; ++block) {",
        output,
    )
    prefix = source.index("        // Only rank 0 owns the prefix row/column.", chain)
    update = source.index("        for (int block_wave = rank;", prefix)
    final = source.rindex("        cluster.sync();")
    return {
        "whole_source_cta_barriers": source.count("__syncthreads();"),
        "whole_source_cluster_barriers": source.count("cluster.sync();"),
        "prechain_cta_barriers": source[output:chain].count("__syncthreads();"),
        "chain_cta_barriers": source[chain:prefix].count("__syncthreads();"),
        "prefix_cta_barriers": source[prefix:update].count("__syncthreads();"),
        "owned_update_cta_barriers": source[update:final].count("__syncthreads();"),
        "shared_arrays": [
            declaration.strip()
            for declaration in source.splitlines()
            if "__shared__" in declaration
        ],
        "chain_active_warps": (
            "warp0 for normalization; warps0-1 for <=64 row products"
        ),
        "blocking_rule": (
            "chain and rank0 update cannot retain barrier0: they diverge; "
            "isolate them on named barriers 1(count64) and 2(count960)"
        ),
    }


def candidate_source() -> str:
    source = pipeline.pipeline_source().replace(pipeline.KERNEL_NAME, KERNEL_NAME)
    kernel_marker = (
        'extern "C" __global__ __cluster_dims__(4, 1, 1) void '
        + KERNEL_NAME
    )
    helpers = '''static __device__ __forceinline__ void producer_sync() {
    asm volatile("bar.sync 1, 64;" ::: "memory");
}

static __device__ __forceinline__ void rank0_consumer_sync() {
    asm volatile("bar.sync 2, 960;" ::: "memory");
}

'''
    if source.count(kernel_marker) != 1:
        raise RuntimeError("pipeline kernel marker changed")
    source = source.replace(kernel_marker, helpers + kernel_marker, 1)

    initial = """        __syncthreads();
        if (rank == 0 && tid == 0 && block_count == 1) {
            cuda::std::uint64_t* remote =
                cluster.map_shared_rank(ready, 1);
"""
    initial_new = """        if (rank == 0) {
            if (warp < 2) producer_sync();
        } else {
            __syncthreads();
        }
        if (rank == 0 && tid == 0 && block_count == 1) {
            cuda::std::uint64_t* remote =
                cluster.map_shared_rank(ready, 0);
"""
    if source.count(initial) != 1:
        raise RuntimeError("initial producer boundary changed")
    source = source.replace(initial, initial_new, 1)

    chain_begin = source.index(
        "        if (rank == 0) {\n"
        "        for (int block = 1; block < block_count; ++block) {"
    )
    prefix_begin = source.index(
        "        // Only rank 0 owns the prefix row/column.", chain_begin
    )
    chain = source[chain_begin:prefix_begin]
    if chain.count("__syncthreads();") != 2:
        raise RuntimeError("expected two chain CTA barriers")
    chain = chain.replace(
        "        if (rank == 0) {",
        "        if (rank == 0 && warp < 2) {",
        1,
    ).replace(
        "for (int row = warp; row < length; row += warps)",
        "for (int row = warp; row < length; row += 2)",
        1,
    ).replace("__syncthreads();", "producer_sync();")
    chain = chain.replace(
        "const int owner = 1 + completed % 3;",
        "const int owner = completed & 3;",
        1,
    ).replace(
        "const int last_owner = 1 + block % 3;",
        "const int last_owner = block & 3;",
        1,
    )
    source = source[:chain_begin] + chain + source[prefix_begin:]

    prefix_barrier = """        }
        __syncthreads();

        if (rank != 0) {
"""
    prefix_new = """        }
        if (rank == 0) {
            if (warp < 2) producer_sync();
        } else {
            __syncthreads();
        }

        if (rank != 0) {
"""
    if source.count(prefix_barrier) != 1:
        raise RuntimeError("prefix/update barrier changed")
    source = source.replace(prefix_barrier, prefix_new, 1)

    other_begin = source.index("        if (rank != 0) {\n")
    final_barrier = source.rindex("        cluster.sync();")
    other = source[other_begin:final_barrier]
    old_header = (
        "        if (rank != 0) {\n"
        "        for (int block = rank - 1; block < block_count; block += 3) {"
    )
    new_header = (
        "        if (rank != 0) {\n"
        "        for (int block = rank; block < block_count; block += 4) {"
    )
    if other.count(old_header) != 1:
        raise RuntimeError("three-consumer update header changed")
    other = other.replace(old_header, new_header, 1)

    rank0 = other.replace(
        new_header,
        "        if (rank == 0 && warp >= 2) {\n"
        "        const int consumer_warp = warp - 2;\n"
        "        const int consumer_warps = 30;\n"
        "        for (int block = 0; block < block_count; block += 4) {",
        1,
    )
    rank0 = rank0.replace(
        "            if (tid == 0) {",
        "            if (consumer_warp == 0 && lane == 0) {",
        1,
    )
    copy_block = """            __syncthreads();
            for (int i = tid; i < storage_band; i += blockDim.x) {
                vectors[block][i] = vectors0[block][i];
                if (block + 1 < block_count) {
                    vectors[block + 1][i] = vectors0[block + 1][i];
                }
            }
            __syncthreads();
"""
    if rank0.count(copy_block) != 1:
        raise RuntimeError("consumer DSM copy block changed")
    rank0 = rank0.replace(copy_block, "            rank0_consumer_sync();\n", 1)
    if rank0.count("__syncthreads();") != 7:
        raise RuntimeError(
            f"expected seven update barriers, got {rank0.count('__syncthreads();')}"
        )
    rank0 = rank0.replace("__syncthreads();", "rank0_consumer_sync();")
    rank0 = rank0.replace(
        "for (int row = warp; row < length; row += warps)",
        "for (int row = consumer_warp; row < length; row += consumer_warps)",
    ).replace(
        "for (int row = warp; row < next_length; row += warps)",
        "for (int row = consumer_warp; row < next_length; row += consumer_warps)",
    ).replace("if (warp == 0)", "if (consumer_warp == 0)")
    source = source[:other_begin] + rank0 + other + source[final_barrier:]
    return source


@functools.cache
def candidate_kernel():
    source = candidate_source()
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source, KERNEL_NAME), KERNEL_NAME)


@torch.no_grad()
def candidate_chase(matrix: torch.Tensor):
    output = matrix.clone()
    reflectors = torch.empty(
        (matrix.shape[0], 1024, 32, 64),
        device=matrix.device,
        dtype=torch.float32,
    )
    candidate_kernel().launch(
        (matrix.shape[0] * 4, 1, 1),
        (1024, 1, 1),
        (output, reflectors),
    )
    return output, reflectors


@contextmanager
def patched(candidate: bool):
    sub._e549_band32_to_tridiagonal_n1024 = (
        candidate_chase if candidate else ORIGINAL_CHASE
    )
    try:
        yield
    finally:
        sub._e549_band32_to_tridiagonal_n1024 = ORIGINAL_CHASE


@torch.no_grad()
def parent(data: torch.Tensor, candidate: bool):
    with patched(candidate):
        return sub.custom_kernel(data)


def matrix_for(rotation: int | None = None) -> torch.Tensor:
    declared = DECLARED_SEED if rotation is None else _combine(DECLARED_SEED, rotation)
    return generate_input(
        60, 1024, 2, benchmark_input_seed(declared), "mixed"
    )


def exact_mask(data: torch.Tensor):
    _, repeated, _, stats = sub._e094_fused_n1024_route(data)
    dynamic = stats[:, 3] / stats[:, 2].clamp_min(1.0e-30)
    ratio = stats[:, 0] / stats[:, 1].clamp_min(1.0e-30).sqrt()
    dense = (
        (dynamic > 1.0e3)
        & (dynamic < 1.0e6)
        & (ratio.abs() < 0.5)
    )
    clustered = (dynamic < 1.01) & (ratio > 1.0) & ~repeated
    repeated = repeated & ~(dense | clustered)
    return ~(dense | repeated | clustered)


@torch.no_grad()
def common_band(exact: torch.Tensor):
    native = sub._e549_native_band32_mask(exact)
    dense = exact[~native].contiguous()
    native_input = exact[native].contiguous()
    reduced, _ = sub.dense_to_band32(
        dense, precision="tf32", save_panels=False
    )
    return torch.cat((reduced, native_input), dim=0), native


def equality(left, right) -> dict:
    return {
        "tridiagonal_bitwise_equal": bool(torch.equal(left[0], right[0])),
        "reflectors_bitwise_equal": bool(torch.equal(left[1], right[1])),
        "tridiagonal_max_abs": float((left[0] - right[0]).abs().amax().item()),
        "reflectors_max_abs": float((left[1] - right[1]).abs().amax().item()),
    }


def elapsed(function) -> float:
    clear_l2_cache()
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    begin.record()
    output = function()
    end.record()
    end.synchronize()
    duration = float(begin.elapsed_time(end))
    del output
    return duration


def paired(production, candidate, pairs: int, label: str) -> dict:
    for function in (production, candidate, candidate, production):
        output = function()
        del output
    torch.cuda.synchronize()
    samples = {"production": [], "candidate": []}
    savings = []
    for pair_index in range(pairs):
        order = (("production", production), ("candidate", candidate))
        if pair_index & 1:
            order = tuple(reversed(order))
        local = {}
        for name, function in order:
            local[name] = elapsed(function)
            samples[name].append(local[name])
        savings.append(local["production"] - local["candidate"])
        print(
            f"{label} {pair_index + 1:02d}/{pairs} "
            f"prod={local['production']:.6f} cand={local['candidate']:.6f} "
            f"save={savings[-1]:+.6f}",
            flush=True,
        )
        watchdog(f"{label}_{pair_index + 1}")
    return {
        "pairs": pairs,
        "production_median_ms": statistics.median(samples["production"]),
        "candidate_median_ms": statistics.median(samples["candidate"]),
        "median_paired_saving_ms": statistics.median(savings),
        "candidate_wins": sum(value > 0.0 for value in savings),
        "samples_ms": samples,
        "paired_savings_ms": savings,
    }


def checked(data: torch.Tensor, output) -> dict:
    result = check_implementation(data, output)
    finite = bool(
        torch.isfinite(output[0]).all().item()
        and torch.isfinite(output[1]).all().item()
    )
    return {"checker": result, "finite": finite,
            "passed": bool(result[0] and finite)}


def write(result: dict) -> None:
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")


@torch.no_grad()
def main() -> None:
    production = production_source()
    candidate = candidate_source()
    result = {
        "experiment": "E762 E549 rank0 intra-CTA warp specialization",
        "submission_sha256": EXPECTED_HASH,
        "environment": environment(),
        "submission_modified": False,
        "secondary_streams": False,
        "barrier_audit": barrier_audit(production),
        "candidate_sync": {
            "producer": "rank0 warps0-1, bar.sync1 count64",
            "rank0_consumer": "rank0 warps2-31, bar.sync2 count960",
            "other_consumers": "ranks1-3 unchanged full CTA barrier0",
            "owners": "block mod4 -> cluster rank0/1/2/3",
            "column_final": "uniform cluster.sync across all 4096 threads",
            "producer_named_barriers": candidate.count("producer_sync();"),
            "rank0_consumer_named_barriers": candidate.count(
                "rank0_consumer_sync();"
            ),
            "rank0_branch_cta_barriers": candidate[
                candidate.index("if (rank == 0 && warp >= 2)"):
                candidate.index("if (rank != 0)", candidate.index("if (rank == 0 && warp >= 2)"))
            ].count("__syncthreads();"),
        },
        "actual_counts": None,
        "compile_feasible": False,
        "stage_stability": [],
        "stage12": None,
        "checks": [],
        "parent32": None,
        "decision": "RUNNING",
    }
    write(result)
    candidate_kernel()
    result["compile_feasible"] = True

    actual = matrix_for()
    exact = actual[exact_mask(actual)].contiguous()
    band, native = common_band(exact)
    result["actual_counts"] = {
        "exact": int(exact.shape[0]),
        "native_band": int(native.sum().item()),
        "common_band": int(band.shape[0]),
    }
    reference = ORIGINAL_CHASE(band)
    for trial in range(12):
        output = candidate_chase(band)
        torch.cuda.synchronize()
        row = {"trial": trial, **equality(output, reference)}
        result["stage_stability"].append(row)
        print(f"stability {trial:02d} {row}", flush=True)
        del output
        watchdog(f"stability_{trial}")
    del reference
    bitwise = all(
        row["tridiagonal_bitwise_equal"]
        and row["reflectors_bitwise_equal"]
        for row in result["stage_stability"]
    )
    if not bitwise:
        result["decision"] = "NO_GO_STAGE_CORRECTNESS"
        result["submission_sha256_at_finish"] = source_hash()
        write(result)
        return

    result["stage12"] = paired(
        lambda: ORIGINAL_CHASE(band),
        lambda: candidate_chase(band),
        12,
        "stage",
    )
    stage_gate = result["stage12"]["median_paired_saving_ms"] >= 1.0
    result["stage_gate"] = {
        "bitwise_12_of_12": bitwise,
        "median_saving_at_least_1_0_ms": stage_gate,
    }
    if not stage_gate:
        result["decision"] = "NO_GO_STAGE_PERFORMANCE"
        result["submission_sha256_at_finish"] = source_hash()
        write(result)
        return

    for rotation in (None, *ROTATIONS):
        data = actual if rotation is None else matrix_for(rotation)
        production_output = parent(data, False)
        candidate_output = parent(data, True)
        row = {
            "label": "actual" if rotation is None else f"rotation_{rotation}",
            "production": checked(data, production_output),
            "candidate": checked(data, candidate_output),
        }
        row["safe"] = bool(
            row["production"]["passed"] and row["candidate"]["passed"]
        )
        result["checks"].append(row)
        print(f"check {row['label']} safe={row['safe']}", flush=True)
        del production_output, candidate_output
        if rotation is not None:
            del data
        watchdog(f"check_{row['label']}")
        write(result)
    checks_safe = all(row["safe"] for row in result["checks"])
    if not checks_safe:
        result["decision"] = "NO_GO_PARENT_CORRECTNESS"
        result["submission_sha256_at_finish"] = source_hash()
        write(result)
        return

    result["parent32"] = paired(
        lambda: parent(actual, False),
        lambda: parent(actual, True),
        32,
        "parent",
    )
    result["gates"] = {
        "stage_bitwise": bitwise,
        "stage_saving_at_least_1_0_ms": stage_gate,
        "actual_plus_4_strict": checks_safe,
        "parent_saving_at_least_0_8_ms": (
            result["parent32"]["median_paired_saving_ms"] >= 0.8
        ),
        "parent_wins_at_least_20_of_32": (
            result["parent32"]["candidate_wins"] >= 20
        ),
    }
    result["decision"] = "GO" if all(result["gates"].values()) else "NO_GO"
    watchdog("finish")
    result["submission_sha256_at_finish"] = source_hash()
    write(result)
    print(json.dumps({
        "decision": result["decision"],
        "stage_saving_ms": result["stage12"]["median_paired_saving_ms"],
        "stage_wins": result["stage12"]["candidate_wins"],
        "parent_saving_ms": result["parent32"]["median_paired_saving_ms"],
        "parent_wins": result["parent32"]["candidate_wins"],
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
