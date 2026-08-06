"""Five-CTA DSM pipeline: one chain producer plus four update consumers."""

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


EXPECTED_HASH = "0a181f419ce4a5dccd4f4cab078045d9a0d31d71a6b8dfcbef27f6f31ee93dfb"
RESULT_PATH = exp.ROOT / "results/b200_band32_dsm_pipeline_cluster5.json"
KERNEL_NAME = "research_b200_e549_band32_n1024_cluster5_dsm_mbarrier"


def assert_hash(stage: str) -> None:
    current = exp.source_hash()
    if current != EXPECTED_HASH:
        raise RuntimeError(f"source drift at {stage}: {current}")


def candidate_source() -> str:
    source = exp.pipeline_source().replace(exp.KERNEL_NAME, KERNEL_NAME)
    replacements = (
        ("__cluster_dims__(4, 1, 1)", "__cluster_dims__(5, 1, 1)"),
        ("const int batch = blockIdx.x / 4;", "const int batch = blockIdx.x / 5;"),
        (
            "const int owner = 1 + completed % 3;",
            "const int owner = 1 + completed % 4;",
        ),
        (
            "const int last_owner = 1 + block % 3;",
            "const int last_owner = 1 + block % 4;",
        ),
        (
            "for (int block = rank - 1; block < block_count; block += 3)",
            "for (int block = rank - 1; block < block_count; block += 4)",
        ),
    )
    for old, new in replacements:
        if source.count(old) != 1:
            raise RuntimeError(f"cluster5 source anchor changed: {old}")
        source = source.replace(old, new, 1)
    return source


@functools.cache
def candidate_kernel():
    result = exp.sub.CUDAKernel(
        exp.sub._fast_nvrtc_compile(candidate_source(), KERNEL_NAME),
        KERNEL_NAME,
    )
    # Nonportable cluster dimensions require the cluster-size opt-in.
    result.set_attribute(14, 1)
    return result


@torch.no_grad()
def candidate_chase(matrix: torch.Tensor):
    output = matrix.clone()
    reflectors = torch.empty(
        (matrix.shape[0], 1024, 32, 64),
        device=matrix.device,
        dtype=torch.float32,
    )
    candidate_kernel().launch(
        (matrix.shape[0] * 5, 1, 1),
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
    assert_hash("cluster5_start")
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
        "experiment": "B200_band32_DSM_mbarrier_cluster5",
        "submission_sha256_before": EXPECTED_HASH,
        "submission_sha256_after": None,
        "submission_modified": False,
        "device": {
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "logical_index": device,
            "name": props.name,
            "uuid": str(props.uuid),
            "multiprocessors": props.multi_processor_count,
            "default_queue_verified": True,
        },
        "foreign_gpu_processes_before": foreign,
        "schedule": {
            "rank0": "sole reflector-chain producer",
            "ranks1_to_4": "block owner=1+block%4, full 32-warp update CTA",
            "hb": "same remote release/local acquire mbarrier proof",
            "occupancy_risk": (
                "31 common-band matrices require 155 clustered CTAs on a "
                "152-SM GB200; a cluster tail wave may dominate completion"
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
    stage_gate = bool(
        bitwise
        and result["stage_timing"] is not None
        and result["stage_timing"]["paired_reduction_fraction"] >= 0.05
    )
    if stage_gate:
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
            assert_hash(f"cluster5_rotation_{global_seed}")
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
        "stage_at_least_five_percent": stage_gate,
        "candidate_actual_checker": actual_ok,
        "candidate_four_rotations_checker": rotations_ok,
        "parent_positive_32_pair_and_at_least_24_wins": faster,
        "passed": stage_gate and actual_ok and rotations_ok and faster,
    }
    result["decision"] = (
        "RESEARCH_PROMOTION_CANDIDATE"
        if result["gate"]["passed"]
        else "REJECT_OR_KEEP_RESEARCH_ONLY"
    )
    assert_hash("cluster5_finish")
    result["submission_sha256_after"] = exp.source_hash()
    RESULT_PATH.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
