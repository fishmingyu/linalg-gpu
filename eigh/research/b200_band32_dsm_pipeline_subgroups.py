"""DSM pipeline with four independently progressing 8-warp consumer groups."""

from __future__ import annotations

import contextlib
import functools
import json
import os
from pathlib import Path
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import research.b200_band32_dsm_pipeline as exp
from eval import _combine
from reference import check_implementation
from research.benchmark_inputs import benchmark_input_seed


RESULT_PATH = exp.ROOT / "results/b200_band32_dsm_pipeline_subgroups.json"
EXPECTED_HASH = "0a181f419ce4a5dccd4f4cab078045d9a0d31d71a6b8dfcbef27f6f31ee93dfb"
KERNEL_NAME = (
    "research_b200_e549_band32_n1024_cluster4_dsm_mbarrier_subgroups"
)


def assert_hash(stage: str) -> None:
    current = exp.source_hash()
    if current != EXPECTED_HASH:
        raise RuntimeError(f"source drift at {stage}: {current}")


def candidate_source() -> str:
    source = exp.pipeline_source().replace(exp.KERNEL_NAME, KERNEL_NAME)
    source = source.replace(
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
        'extern "C" __global__ __cluster_dims__(4, 1, 1) void '
        + KERNEL_NAME
    )
    helper = (
        "static __device__ __forceinline__ void consumer_group_sync(\n"
        "    int subgroup\n"
        ") {\n"
        "    asm volatile(\"bar.sync %0, 256;\"\n"
        "                 :: \"r\"(subgroup + 1) : \"memory\");\n"
        "}\n\n"
    )
    if source.count(kernel_marker) != 1:
        raise RuntimeError("kernel marker changed")
    source = source.replace(kernel_marker, helper + kernel_marker, 1)

    begin = source.index(
        "        if (rank != 0) {\n"
        "        for (int block = rank - 1; block < block_count; block += 3) {"
    )
    end = source.rindex("        cluster.sync();")
    update = source[begin:end]
    header = (
        "        if (rank != 0) {\n"
        "        for (int block = rank - 1; block < block_count; block += 3) {"
    )
    replacement = (
        "        if (rank != 0) {\n"
        "        const int subgroup = warp >> 3;\n"
        "        const int local_warp = warp & 7;\n"
        "        const int local_warps = 8;\n"
        "        const int local_tid = local_warp * 32 + lane;\n"
        "        for (int block = rank - 1 + subgroup * 3;\n"
        "             block < block_count; block += 12) {"
    )
    if update.count(header) != 1:
        raise RuntimeError("consumer update header changed")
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
    sync_count = update.count("__syncthreads();")
    if sync_count != 9:
        raise RuntimeError(f"expected nine consumer CTA barriers, got {sync_count}")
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
    return source[:begin] + update + source[end:]


@functools.cache
def candidate_kernel():
    return exp.sub.CUDAKernel(
        exp.sub._fast_nvrtc_compile(candidate_source(), KERNEL_NAME),
        KERNEL_NAME,
    )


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


@contextlib.contextmanager
def patched(enabled: bool):
    exp.sub._e549_band32_to_tridiagonal_n1024 = (
        candidate_chase if enabled else exp.ORIGINAL_CHASE
    )
    try:
        yield
    finally:
        exp.sub._e549_band32_to_tridiagonal_n1024 = exp.ORIGINAL_CHASE


@torch.no_grad()
def parent(data: torch.Tensor, candidate: bool):
    with patched(candidate):
        return exp.sub.custom_kernel(data)


@torch.no_grad()
def checks(data: torch.Tensor):
    production = parent(data, False)
    candidate = parent(data, True)
    torch.cuda.synchronize()
    result = {
        "production": check_implementation(data, production),
        "candidate": check_implementation(data, candidate),
    }
    del production, candidate
    return result


@torch.no_grad()
def main():
    assert_hash("subgroups_start")
    device = torch.cuda.current_device()
    if int(torch.cuda.current_stream(device).cuda_stream) != int(
        torch.cuda.default_stream(device).cuda_stream
    ):
        raise RuntimeError("not on default CUDA queue")
    props = torch.cuda.get_device_properties(device)
    foreign = exp.foreign_processes(str(props.uuid))
    if foreign:
        raise RuntimeError(f"assigned GPU is not exclusive: {foreign}")

    result = {
        "experiment": "B200_band32_DSM_mbarrier_consumer_subgroups",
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
        "schedule": {
            "producer": "rank0 full 32-warp reflector chain",
            "consumers": "ranks1-3, each four independent 8-warp groups",
            "block": "rank-1 + subgroup*3 + wave*12",
            "wait": "one acquire mbarrier wait per subgroup/block",
            "local_barrier": "bar.sync subgroup+1, 256; no cross-subgroup wait",
            "hb": (
                "producer CTA sync -> remote DSM mbarrier release -> local "
                "consumer acquire -> subgroup named barrier -> update"
            ),
            "auxiliary_streams": False,
        },
        "stage_stability": [],
        "stage_timing": None,
        "actual_checks": None,
        "parent_timing": None,
        "rotations": [],
        "gate": None,
        "decision": "RUNNING",
    }
    RESULT_PATH.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")

    actual = exp.matrix_for(exp.DECLARED_SEED)
    exact = actual[exp.exact_mask(actual)].contiguous()
    band, _ = exp.common_band(exact)
    reference = exp.ORIGINAL_CHASE(band)
    for trial in range(exp.STABILITY_TRIALS):
        candidate = candidate_chase(band)
        torch.cuda.synchronize()
        row = {"trial": trial, **exp.equality(candidate, reference)}
        result["stage_stability"].append(row)
        print(
            f"stability trial={trial + 1:02d}/{exp.STABILITY_TRIALS} {row}",
            flush=True,
        )
        del candidate
    del reference
    bitwise = all(
        row["tridiagonal_bitwise_equal"]
        and row["reflectors_bitwise_equal"]
        for row in result["stage_stability"]
    )
    if bitwise:
        result["stage_timing"] = exp.strict_pairs(
            lambda: exp.ORIGINAL_CHASE(band),
            lambda: candidate_chase(band),
            exp.STAGE_PAIRS,
            "stage",
        )
        result["actual_checks"] = checks(actual)
        result["parent_timing"] = exp.strict_pairs(
            lambda: parent(actual, False),
            lambda: parent(actual, True),
            exp.PARENT_PAIRS,
            "parent",
        )
        for global_seed in exp.ROTATIONS:
            declared = _combine(exp.DECLARED_SEED, global_seed)
            data = exp.matrix_for(declared)
            row = {
                "global_seed": global_seed,
                "declared_seed": declared,
                "effective_seed": benchmark_input_seed(declared),
                "checks": checks(data),
            }
            result["rotations"].append(row)
            print(f"rotation={global_seed} checks={row['checks']}", flush=True)
            del data
            assert_hash(f"subgroups_rotation_{global_seed}")
            RESULT_PATH.write_text(
                json.dumps(result, indent=2, sort_keys=True) + "\n"
            )

    actual_ok = bool(
        result["actual_checks"] is not None
        and result["actual_checks"]["candidate"][0]
    )
    rotations_ok = bool(
        len(result["rotations"]) == len(exp.ROTATIONS)
        and all(row["checks"]["candidate"][0] for row in result["rotations"])
    )
    faster = bool(
        result["parent_timing"] is not None
        and result["parent_timing"]["paired_saving_median_ms"] > 0.0
        and result["parent_timing"]["candidate_faster_pairs"] >= 24
    )
    result["gate"] = {
        "stage_bitwise_12_of_12": bitwise,
        "candidate_actual_checker": actual_ok,
        "candidate_four_rotations_checker": rotations_ok,
        "parent_positive_32_pair_and_at_least_24_wins": faster,
        "passed": bitwise and actual_ok and rotations_ok and faster,
    }
    result["decision"] = (
        "RESEARCH_PROMOTION_CANDIDATE"
        if result["gate"]["passed"]
        else "REJECT_OR_KEEP_RESEARCH_ONLY"
    )
    assert_hash("subgroups_finish")
    result["submission_sha256_after"] = exp.source_hash()
    RESULT_PATH.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
