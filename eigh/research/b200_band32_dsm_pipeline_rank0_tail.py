"""DSM pipeline variant where rank 0 consumes one quarter after its chain.

Ranks 1/2/3 update block residues 0/1/2 while rank 0 produces the reflector
chain.  After publishing the final reflector, rank 0 updates residue 3.  This
preserves four-way update ownership without introducing divergent CTA
barriers inside the producer: rank 0 begins its ordinary update loop only
after every producer-thread ``__syncthreads`` has completed.
"""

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


RESULT_PATH = exp.ROOT / "results/b200_band32_dsm_pipeline_rank0_tail.json"
KERNEL_NAME = (
    "research_b200_e549_band32_n1024_cluster4_dsm_mbarrier_rank0_tail"
)


def candidate_source() -> str:
    source = exp.pipeline_source().replace(exp.KERNEL_NAME, KERNEL_NAME)
    replacements = (
        (
            "const int owner = 1 + completed % 3;",
            "const int owner = (completed + 1) & 3;",
        ),
        (
            "const int last_owner = 1 + block % 3;",
            "const int last_owner = (block + 1) & 3;",
        ),
        (
            "        if (rank != 0) {\n"
            "        for (int block = rank - 1; block < block_count; block += 3) {",
            "        {\n"
            "        for (int block = (rank + 3) & 3; "
            "block < block_count; block += 4) {",
        ),
    )
    for old, new in replacements:
        if source.count(old) != 1:
            raise RuntimeError(f"rank0-tail source anchor changed: {old}")
        source = source.replace(old, new, 1)
    return source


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
def stability(band: torch.Tensor):
    reference = exp.ORIGINAL_CHASE(band)
    rows = []
    for trial in range(exp.STABILITY_TRIALS):
        candidate = candidate_chase(band)
        torch.cuda.synchronize()
        row = {"trial": trial, **exp.equality(candidate, reference)}
        rows.append(row)
        print(
            f"stability trial={trial + 1:02d}/{exp.STABILITY_TRIALS} {row}",
            flush=True,
        )
        del candidate
    del reference
    return rows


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
    exp.assert_hash("rank0_tail_start")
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
        "experiment": "B200_band32_DSM_mbarrier_rank0_tail",
        "submission_sha256_before": exp.EXPECTED_HASH,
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
            "rank0": "produce entire chain, then update blocks 3 mod 4",
            "rank1": "consume/update blocks 0 mod 4 during chain",
            "rank2": "consume/update blocks 1 mod 4 during chain",
            "rank3": "consume/update blocks 2 mod 4 during chain",
            "owner": "(block + 1) & 3",
            "hb": (
                "same remote release/local acquire mbarrier proof as base DSM "
                "pipeline; rank0 consumes only after its full chain"
            ),
            "auxiliary_streams": False,
        },
        "stage_stability": None,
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
    result["stage_stability"] = stability(band)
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
            exp.assert_hash(f"rank0_tail_rotation_{global_seed}")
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
    exp.assert_hash("rank0_tail_finish")
    result["submission_sha256_after"] = exp.source_hash()
    RESULT_PATH.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
