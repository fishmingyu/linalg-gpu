"""Cluster-DSM/mbarrier producer-consumer pipeline for E549 B32 chase.

Research only: this module derives a uniquely named CUDA kernel at runtime and
temporarily monkey-patches the E549 chase call site for parent measurements.
It never edits ``submission.py``.

Tile lifetime for one output column c and band block b:

  old C_b --producer read--> v_(b+1) --DSM publish/release--> ready[b]
      --consumer acquire/copy--> update D_b and C_b in place

The producer may read old C_(b+1) while the consumer updates C_b because the
two cross tiles are disjoint.  The existing column-final cluster barrier waits
for every consumer update before the producer starts column c+1.  Each ready
barrier lives in its consumer CTA's local shared memory; producer rank 0 uses a
remote DSM mbarrier.arrive.release.cluster, and consumer thread 0 performs a
local mbarrier.try_wait.parity.acquire.cluster before copying rank-0 vectors.
"""

from __future__ import annotations

import contextlib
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
from utils import clear_l2_cache


EXPECTED_HASH = "1862646e82a51ee4fb477f88e80a951b653b6a1795d4c6f8c77e442eb1333acc"
RESULT_PATH = ROOT / "results/b200_band32_dsm_pipeline.json"
KERNEL_NAME = "research_b200_e549_band32_n1024_cluster4_dsm_mbarrier_pipeline"
DECLARED_SEED = 770002
ROTATIONS = (17, 5907, 99173, 20260703)
STABILITY_TRIALS = 12
STAGE_PAIRS = 24
PARENT_PAIRS = 32
ORIGINAL_CHASE = sub._e549_band32_to_tridiagonal_n1024


def source_hash() -> str:
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def assert_hash(stage: str) -> None:
    current = source_hash()
    if current != EXPECTED_HASH:
        raise RuntimeError(f"source drift at {stage}: {current}")


def pipeline_source() -> str:
    source = (
        sub._e184_n512_cluster2_source()
        .replace("constexpr int n = 512;", "constexpr int n = 1024;")
        .replace("constexpr int max_blocks = 16;", "constexpr int max_blocks = 32;")
        .replace("__cluster_dims__(2, 1, 1)", "__cluster_dims__(4, 1, 1)")
        .replace("const int batch = blockIdx.x >> 1;", "const int batch = blockIdx.x / 4;")
        .replace("block += 2", "block += 4")
        .replace(sub._E184_N512_CLUSTER2_NAME, KERNEL_NAME)
    )
    include = "#include <cooperative_groups.h>"
    if source.count(include) != 1:
        raise RuntimeError("cooperative-groups include changed")
    source = source.replace(
        include,
        include + "\n#include <cuda/ptx>",
        1,
    )
    scalar = "    __shared__ float scalar;\n"
    if source.count(scalar) != 1:
        raise RuntimeError("shared scratch declaration changed")
    source = source.replace(
        scalar,
        scalar
        + "    __shared__ alignas(8) cuda::std::uint64_t ready[max_blocks];\n",
        1,
    )

    output_loop = (
        "    for (int output_column = 0; output_column < n - 2; ++output_column) {"
    )
    if source.count(output_loop) != 1:
        raise RuntimeError("output-column loop changed")
    source = source.replace(
        output_loop,
        "    // A remote producer will arrive on each consumer-local mbarrier.\n"
        "    if (tid < max_blocks) {\n"
        "        cuda::ptx::mbarrier_init(&ready[tid], 1u);\n"
        "    }\n"
        "    cluster.sync();\n"
        "    auto vectors0 = cluster.map_shared_rank(vectors, 0);\n\n"
        + output_loop,
        1,
    )

    v0 = (
        "        // Generate v_0 directly from the target band column.\n"
        "        if (warp == 0) {"
    )
    if source.count(v0) != 1:
        raise RuntimeError("v0 producer changed")
    source = source.replace(
        v0,
        "        // Rank 0 is the sole reflector-chain producer.\n"
        "        if (rank == 0 && warp == 0) {",
        1,
    )

    chain_comment = (
        "        // The first column of H_k is all that is needed to create the next\n"
    )
    initial_sync = "        __syncthreads();\n\n" + chain_comment
    if source.count(initial_sync) != 1:
        raise RuntimeError("v0 completion boundary changed")
    source = source.replace(
        initial_sync,
        "        __syncthreads();\n"
        "        if (rank == 0 && tid == 0 && block_count == 1) {\n"
        "            cuda::std::uint64_t* remote =\n"
        "                cluster.map_shared_rank(ready, 1);\n"
        "            cuda::ptx::mbarrier_arrive(\n"
        "                cuda::ptx::sem_release, cuda::ptx::scope_cluster,\n"
        "                cuda::ptx::space_cluster, remote);\n"
        "        }\n\n"
        + chain_comment,
        1,
    )

    chain_start = source.index(
        "        for (int block = 1; block < block_count; ++block) {"
    )
    prefix_start = source.index(
        "        // Only rank 0 owns the prefix row/column.", chain_start
    )
    chain = source[chain_start:prefix_start]
    chain_tail = "            __syncthreads();\n        }\n\n"
    if not chain.endswith(chain_tail):
        raise RuntimeError("reflector-chain tail changed")
    chain = chain[: -len(chain_tail)] + (
        "            __syncthreads();\n"
        "            if (tid == 0) {\n"
        "                const int completed = block - 1;\n"
        "                const int owner = 1 + completed % 3;\n"
        "                cuda::std::uint64_t* remote =\n"
        "                    cluster.map_shared_rank(ready, owner);\n"
        "                cuda::ptx::mbarrier_arrive(\n"
        "                    cuda::ptx::sem_release, cuda::ptx::scope_cluster,\n"
        "                    cuda::ptx::space_cluster, remote + completed);\n"
        "                if (block + 1 == block_count) {\n"
        "                    const int last_owner = 1 + block % 3;\n"
        "                    cuda::std::uint64_t* last_remote =\n"
        "                        cluster.map_shared_rank(ready, last_owner);\n"
        "                    cuda::ptx::mbarrier_arrive(\n"
        "                        cuda::ptx::sem_release,\n"
        "                        cuda::ptx::scope_cluster,\n"
        "                        cuda::ptx::space_cluster, last_remote + block);\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "        }\n\n"
    )
    source = (
        source[:chain_start]
        + "        if (rank == 0) {\n"
        + chain
        + source[prefix_start:]
    )

    update_header = "        for (int block = rank; block < block_count; block += 4) {"
    if source.count(update_header) != 1:
        raise RuntimeError("owned update loop changed")
    update_start = source.index(update_header)
    column_barrier = source.rindex("        cluster.sync();")
    update = source[update_start:column_barrier]
    wait_and_copy = (
        "        for (int block = rank - 1; block < block_count; block += 3) {\n"
        "            if (tid == 0) {\n"
        "                const cuda::std::uint32_t phase = output_column & 1;\n"
        "                while (!cuda::ptx::mbarrier_try_wait_parity(\n"
        "                    cuda::ptx::sem_acquire, cuda::ptx::scope_cluster,\n"
        "                    &ready[block], phase, 1000000u)) {}\n"
        "            }\n"
        "            __syncthreads();\n"
        "            for (int i = tid; i < storage_band; i += blockDim.x) {\n"
        "                vectors[block][i] = vectors0[block][i];\n"
        "                if (block + 1 < block_count) {\n"
        "                    vectors[block + 1][i] = vectors0[block + 1][i];\n"
        "                }\n"
        "            }\n"
        "            __syncthreads();"
    )
    update = update.replace(update_header, wait_and_copy, 1)
    source = (
        source[:update_start]
        + "        if (rank != 0) {\n"
        + update
        + "        }\n"
        + source[column_barrier:]
    )

    tail = "        cluster.sync();\n    }\n}\n"
    if not source.endswith(tail):
        raise RuntimeError("kernel tail changed")
    source = source[: -len(tail)] + (
        "        cluster.sync();\n"
        "    }\n"
        "    if (tid < max_blocks) {\n"
        "        cuda::ptx::mbarrier_inval(&ready[tid]);\n"
        "    }\n"
        "}\n"
    )
    return source


@functools.cache
def pipeline_kernel():
    return sub.CUDAKernel(
        sub._fast_nvrtc_compile(pipeline_source(), KERNEL_NAME),
        KERNEL_NAME,
    )


@torch.no_grad()
def pipeline_chase(matrix: torch.Tensor):
    output = matrix.clone()
    reflectors = torch.empty(
        (matrix.shape[0], 1024, 32, 64),
        device=matrix.device,
        dtype=torch.float32,
    )
    pipeline_kernel().launch(
        (matrix.shape[0] * 4, 1, 1),
        (1024, 1, 1),
        (output, reflectors),
    )
    return output, reflectors


@contextlib.contextmanager
def patched_candidate(enabled: bool):
    sub._e549_band32_to_tridiagonal_n1024 = (
        pipeline_chase if enabled else ORIGINAL_CHASE
    )
    try:
        yield
    finally:
        sub._e549_band32_to_tridiagonal_n1024 = ORIGINAL_CHASE


@torch.no_grad()
def parent(data: torch.Tensor, candidate: bool):
    with patched_candidate(candidate):
        return sub.custom_kernel(data)


def matrix_for(declared_seed: int):
    return generate_input(
        60, 1024, 2, benchmark_input_seed(declared_seed), "mixed"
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


def timed_once(function) -> float:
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
def strict_pairs(production, candidate, pairs: int, label: str):
    for function in (production, candidate, candidate, production):
        output = function()
        del output
    torch.cuda.synchronize()
    samples = {"production": [], "candidate": []}
    savings = []
    orders = []
    for pair_index in range(pairs):
        order = (
            (("production", production), ("candidate", candidate))
            if pair_index % 2 == 0
            else (("candidate", candidate), ("production", production))
        )
        local = {}
        orders.append(",".join(name for name, _ in order))
        for name, function in order:
            local[name] = timed_once(function)
            samples[name].append(local[name])
        saving = local["production"] - local["candidate"]
        savings.append(saving)
        print(
            f"{label} pair={pair_index + 1:02d}/{pairs} "
            f"prod={local['production']:.6f} cand={local['candidate']:.6f} "
            f"saving={saving:+.6f}",
            flush=True,
        )
    production_median = statistics.median(samples["production"])
    candidate_median = statistics.median(samples["candidate"])
    paired_saving = statistics.median(savings)
    return {
        "pairs": pairs,
        "orders": orders,
        "production_samples_ms": samples["production"],
        "candidate_samples_ms": samples["candidate"],
        "paired_savings_ms": savings,
        "production_median_ms": production_median,
        "candidate_median_ms": candidate_median,
        "paired_saving_median_ms": paired_saving,
        "paired_reduction_fraction": paired_saving / production_median,
        "candidate_faster_pairs": sum(value > 0.0 for value in savings),
    }


def equality(left, right):
    return {
        "tridiagonal_bitwise_equal": bool(torch.equal(left[0], right[0])),
        "reflectors_bitwise_equal": bool(torch.equal(left[1], right[1])),
        "tridiagonal_max_abs": float((left[0] - right[0]).abs().amax().item()),
        "reflectors_max_abs": float((left[1] - right[1]).abs().amax().item()),
    }


@torch.no_grad()
def stability(band: torch.Tensor):
    reference = ORIGINAL_CHASE(band)
    rows = []
    for trial in range(STABILITY_TRIALS):
        candidate = pipeline_chase(band)
        torch.cuda.synchronize()
        row = {"trial": trial, **equality(candidate, reference)}
        rows.append(row)
        print(f"stability trial={trial + 1:02d}/{STABILITY_TRIALS} {row}", flush=True)
        del candidate
    del reference
    return rows


@torch.no_grad()
def parent_checks(data: torch.Tensor):
    production = parent(data, False)
    candidate = parent(data, True)
    torch.cuda.synchronize()
    checks = {
        "production": check_implementation(data, production),
        "candidate": check_implementation(data, candidate),
    }
    del production, candidate
    return checks


def foreign_processes(uuid: str):
    completed = subprocess.run(
        [
            "nvidia-smi",
            "--query-compute-apps=pid,gpu_uuid,used_memory",
            "--format=csv,noheader,nounits",
        ],
        check=True,
        text=True,
        capture_output=True,
    )
    rows = []
    for line in completed.stdout.splitlines():
        fields = [item.strip() for item in line.split(",")]
        if len(fields) >= 3 and fields[1] == uuid and int(fields[0]) != os.getpid():
            rows.append(fields)
    return rows


@torch.no_grad()
def main():
    assert_hash("start")
    device = torch.cuda.current_device()
    current = int(torch.cuda.current_stream(device).cuda_stream)
    default = int(torch.cuda.default_stream(device).cuda_stream)
    if current != default:
        raise RuntimeError("not on default CUDA queue")
    props = torch.cuda.get_device_properties(device)
    foreign = foreign_processes(str(props.uuid))
    if foreign:
        raise RuntimeError(f"assigned GPU is not exclusive: {foreign}")

    result = {
        "experiment": "B200_band32_DSM_mbarrier_pipeline",
        "submission_sha256_before": EXPECTED_HASH,
        "submission_sha256_after": None,
        "submission_modified": False,
        "device": {
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "logical_index": device,
            "name": props.name,
            "uuid": str(props.uuid),
            "default_queue_verified": True,
        },
        "foreign_gpu_processes_before": foreign,
        "lifecycle_and_hb": {
            "producer": "cluster rank0 computes v_b sequentially from old C_(b-1)",
            "publish": (
                "rank0 CTA sync orders all vector writes; remote DSM "
                "mbarrier.arrive.release.cluster signals consumer-local ready[b]"
            ),
            "consume": (
                "consumer thread0 local mbarrier.try_wait.parity.acquire.cluster; "
                "CTA sync; copy v_b/v_(b+1) from rank0 DSM; CTA sync; update"
            ),
            "overwrite_rule": (
                "C_b may be overwritten only after producer has derived and "
                "published v_(b+1) from old C_b"
            ),
            "overlap_rule": (
                "update of C_b overlaps producer read of C_(b+1); tiles are disjoint"
            ),
            "next_column": (
                "uniform column-final cluster.sync waits all consumers before "
                "rank0 reads any tile for column c+1"
            ),
            "phase_rule": (
                "block_count decreases monotonically; every still-live b is used "
                "once per column, so output_column&1 is its mbarrier parity"
            ),
        },
        "candidate": {
            "kernel": KERNEL_NAME,
            "cluster_ctas": 4,
            "producer_rank": 0,
            "consumer_ranks": [1, 2, 3],
            "consumer_owner": "1 + block % 3",
            "threads_per_cta": 1024,
            "auxiliary_streams": False,
        },
        "actual_counts": None,
        "stage_stability": None,
        "stage_timing": None,
        "actual_checks": None,
        "parent_timing": None,
        "rotations": [],
        "gate": None,
        "decision": "RUNNING",
    }
    RESULT_PATH.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")

    actual = matrix_for(DECLARED_SEED)
    exact = actual[exact_mask(actual)].contiguous()
    band, native = common_band(exact)
    result["actual_counts"] = {
        "exact": int(exact.shape[0]),
        "native_band": int(native.sum().item()),
        "common_band": int(band.shape[0]),
    }

    result["stage_stability"] = stability(band)
    bitwise = all(
        row["tridiagonal_bitwise_equal"]
        and row["reflectors_bitwise_equal"]
        for row in result["stage_stability"]
    )
    if bitwise:
        result["stage_timing"] = strict_pairs(
            lambda: ORIGINAL_CHASE(band),
            lambda: pipeline_chase(band),
            STAGE_PAIRS,
            "stage",
        )
        result["actual_checks"] = parent_checks(actual)
        result["parent_timing"] = strict_pairs(
            lambda: parent(actual, False),
            lambda: parent(actual, True),
            PARENT_PAIRS,
            "parent",
        )
        for global_seed in ROTATIONS:
            declared = _combine(DECLARED_SEED, global_seed)
            data = matrix_for(declared)
            checks = parent_checks(data)
            row = {
                "global_seed": global_seed,
                "declared_seed": declared,
                "effective_seed": benchmark_input_seed(declared),
                "checks": checks,
            }
            result["rotations"].append(row)
            print(f"rotation={global_seed} checks={checks}", flush=True)
            del data
            assert_hash(f"rotation_{global_seed}")
            RESULT_PATH.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")

    actual_ok = bool(
        result["actual_checks"] is not None
        and result["actual_checks"]["candidate"][0]
    )
    rotations_ok = bool(
        len(result["rotations"]) == len(ROTATIONS)
        and all(row["checks"]["candidate"][0] for row in result["rotations"])
    )
    parent_faster = bool(
        result["parent_timing"] is not None
        and result["parent_timing"]["paired_saving_median_ms"] > 0.0
        and result["parent_timing"]["candidate_faster_pairs"] >= 24
    )
    result["gate"] = {
        "stage_bitwise_12_of_12": bitwise,
        "candidate_actual_checker": actual_ok,
        "candidate_four_rotations_checker": rotations_ok,
        "parent_positive_32_pair_and_at_least_24_wins": parent_faster,
        "passed": bitwise and actual_ok and rotations_ok and parent_faster,
    }
    result["decision"] = (
        "RESEARCH_PROMOTION_CANDIDATE"
        if result["gate"]["passed"]
        else "REJECT_OR_KEEP_RESEARCH_ONLY"
    )
    assert_hash("finish")
    result["submission_sha256_after"] = source_hash()
    RESULT_PATH.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
