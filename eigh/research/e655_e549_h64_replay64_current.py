"""Current-hash validation of the sole surviving E549 H64 retile.

Production uses 32 output columns and two warps per replay CTA.  Historical
E628 data made 64 columns/two warps the only retile with a plausible parent
effect.  This harness changes only that launch geometry in a monkey-patched
research function; ``submission.py`` is never edited.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time

import torch
import triton


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import submission as sub
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


EXPECTED_HASH = (
    "f00baf90c513f060726f1beccf3ff978bf0deda1938eedc49cc0c03dc018eba9"
)
EXPECTED_GPU3_UUID = "d48750bd-4fd9-e0cc-f722-20f4efab25bf"
OUTPUT = ROOT / "results/e655_e549_h64_replay64_current.json"
DECLARED_SEED = 770002
ROTATIONS = (17, 5907, 99173, 20260703)
STAGE_PAIRS = 24
PARENT_PAIRS = 32
PARENT_GATE_MS = 0.20
ORIGINAL = sub._e549_sparse_wy1024_replay


def source_hash() -> str:
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def require_hash(stage: str) -> None:
    actual = source_hash()
    if actual != EXPECTED_HASH:
        raise RuntimeError(
            f"submission drift at {stage}: expected {EXPECTED_HASH}, got {actual}"
        )


def environment_audit() -> dict:
    require_hash("environment")
    device = torch.cuda.current_device()
    props = torch.cuda.get_device_properties(device)
    uuid = str(props.uuid)
    if uuid != EXPECTED_GPU3_UUID:
        raise RuntimeError(f"wrong physical GPU3 UUID: {uuid}")
    current = int(torch.cuda.current_stream(device).cuda_stream)
    default = int(torch.cuda.default_stream(device).cuda_stream)
    if current != default:
        raise RuntimeError(f"non-default stream: {current} != {default}")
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
    foreign = []
    for line in completed.stdout.splitlines():
        fields = [field.strip() for field in line.split(",")]
        if len(fields) < 3:
            continue
        process_uuid = fields[1].removeprefix("GPU-")
        if process_uuid == uuid and int(fields[0]) != os.getpid():
            foreign.append({"pid": int(fields[0]), "used_memory_mib": fields[2]})
    if foreign:
        raise RuntimeError(f"foreign process on GPU3: {foreign}")
    return {
        "logical_index": device,
        "name": props.name,
        "uuid": uuid,
        "current_stream": current,
        "default_stream": default,
        "default_stream_verified": True,
        "foreign_compute_processes": foreign,
    }


@torch.no_grad()
def candidate_replay(vectors: torch.Tensor, reflectors: torch.Tensor):
    batch = vectors.shape[0]
    operators = torch.empty(
        (batch, 32, 32, 64, 64),
        device=vectors.device,
        dtype=torch.float32,
    )
    sub._e549_build_band32_sparse_wy1024[
        (batch, sub._E549_ACTIVE_SPARSE_WY_OPERATORS)
    ](
        reflectors,
        operators,
        num_warps=2,
        num_stages=1,
    )
    output = vectors.clone()
    sub._e549_band32_sparse_wy1024_replay[(batch, triton.cdiv(1024, 64))](
        output,
        operators,
        block_cols=64,
        num_warps=2,
        num_stages=1,
    )
    return output


@contextlib.contextmanager
def patched(candidate: bool):
    sub._e549_sparse_wy1024_replay = candidate_replay if candidate else ORIGINAL
    try:
        yield
    finally:
        sub._e549_sparse_wy1024_replay = ORIGINAL


@torch.no_grad()
def parent(matrix: torch.Tensor, candidate: bool):
    with patched(candidate):
        return sub.custom_kernel(matrix)


def matrix_for(declared_seed: int):
    return generate_input(
        60,
        1024,
        2,
        benchmark_input_seed(declared_seed),
        "mixed",
    )


@torch.no_grad()
def capture_stage_inputs(matrix: torch.Tensor):
    captured = []

    def wrapper(vectors: torch.Tensor, reflectors: torch.Tensor):
        captured.append((vectors, reflectors))
        return ORIGINAL(vectors, reflectors)

    sub._e549_sparse_wy1024_replay = wrapper
    try:
        output = sub.custom_kernel(matrix)
        torch.cuda.synchronize()
    finally:
        sub._e549_sparse_wy1024_replay = ORIGINAL
    if len(captured) != 1:
        raise RuntimeError(f"expected one E549 replay call, got {len(captured)}")
    return output, captured[0]


@torch.no_grad()
def output_check(function, matrix: torch.Tensor) -> dict:
    try:
        output = function()
        torch.cuda.synchronize()
        checker = check_implementation(matrix, output)
        finite = bool(
            torch.isfinite(output[0]).all().item()
            and torch.isfinite(output[1]).all().item()
        )
        result = {"checker": checker, "all_finite": finite}
        del output
        return result
    except Exception as error:
        torch.cuda.synchronize()
        return {"checker": [False, repr(error)], "all_finite": False}


def timed_once(function) -> float:
    clear_l2_cache()
    torch.cuda.synchronize()
    begin = time.perf_counter()
    output = function()
    torch.cuda.synchronize()
    elapsed = (time.perf_counter() - begin) * 1000.0
    del output
    return elapsed


@torch.no_grad()
def alternating_pairs(production, candidate, pairs: int, label: str) -> dict:
    for function in (production, candidate, candidate, production):
        output = function()
        del output
    torch.cuda.synchronize()
    samples = {"production": [], "candidate": []}
    savings = []
    for pair_index in range(pairs):
        arms = (
            (("production", production), ("candidate", candidate))
            if pair_index % 2 == 0
            else (("candidate", candidate), ("production", production))
        )
        row = {}
        for name, function in arms:
            row[name] = timed_once(function)
            samples[name].append(row[name])
        saving = row["production"] - row["candidate"]
        savings.append(saving)
        print(
            f"{label} pair={pair_index + 1:02d}/{pairs} "
            f"production={row['production']:.6f} "
            f"candidate={row['candidate']:.6f} saving={saving:+.6f}",
            flush=True,
        )
        require_hash(f"{label}_{pair_index + 1}")
    production_median = statistics.median(samples["production"])
    candidate_median = statistics.median(samples["candidate"])
    paired_median = statistics.median(savings)
    return {
        "pairs": pairs,
        "production_median_ms": production_median,
        "candidate_median_ms": candidate_median,
        "independent_saving_ms": production_median - candidate_median,
        "paired_saving_median_ms": paired_median,
        "paired_improvement_fraction": paired_median / production_median,
        "candidate_faster_pairs": sum(value > 0.0 for value in savings),
        "production_samples_ms": samples["production"],
        "candidate_samples_ms": samples["candidate"],
        "paired_savings_ms": savings,
    }


def passed(result: dict) -> bool:
    return bool(result["checker"][0] and result["all_finite"])


def history_map() -> dict:
    return {
        "current_geometry": {
            "builder_pairs_per_matrix": 528,
            "operator_shape": [32, 32, 64, 64],
            "replay_block_cols": 32,
            "replay_warps": 2,
            "serial_h64_dots_per_cta": 528,
        },
        "excluded": {
            "persistent_shared_q": (
                "high-risk overlapping in-place row updates; excluded by task"
            ),
            "mechanical_cuda_port": (
                "does not change 528-dot dependency chain; excluded by task"
            ),
            "low_precision_operator": (
                "E625/E626/BW542 closed FP16/BF16 or TF32x1 builder/storage"
            ),
            "packed_workspace": (
                "active builder retained square strides because packed layout "
                "regressed replay locality"
            ),
            "other_retiles": (
                "E628 swept 16/32/64/128 columns and 1/2/4/8 warps; only "
                "64 columns, 2 warps had a plausible historical parent effect"
            ),
        },
        "selected": (
            "replay only: block_cols 32->64, grid 32->16, warps remain 2; "
            "builder, H64 workspace, precision, operator order unchanged"
        ),
        "historical_e628": {
            "bitwise_output": True,
            "parent_saving_ms_gpu1": 0.310337,
            "parent_wins_gpu1": "21/32",
            "reason_for_recheck": (
                "old measurements contained long warmup tails and predated "
                "the current route schedule"
            ),
        },
    }


@torch.no_grad()
def main() -> None:
    require_hash("start")
    environment_before = environment_audit()
    actual = matrix_for(DECLARED_SEED)
    production_parent, (vectors, reflectors) = capture_stage_inputs(actual)
    production_stage = ORIGINAL(vectors, reflectors)
    candidate_stage = candidate_replay(vectors, reflectors)
    torch.cuda.synchronize()
    stage_checks = {
        "bitwise_equal": bool(torch.equal(production_stage, candidate_stage)),
        "max_abs_difference": float(
            (production_stage - candidate_stage).abs().amax().item()
        ),
        "captured_vectors_shape": list(vectors.shape),
        "captured_reflectors_shape": list(reflectors.shape),
    }
    del production_stage, candidate_stage
    stage_timing = alternating_pairs(
        lambda: ORIGINAL(vectors, reflectors),
        lambda: candidate_replay(vectors, reflectors),
        STAGE_PAIRS,
        "stage",
    )
    require_hash("after_stage24")

    actual_checks = {
        "production": {
            "checker": check_implementation(actual, production_parent),
            "all_finite": bool(
                torch.isfinite(production_parent[0]).all().item()
                and torch.isfinite(production_parent[1]).all().item()
            ),
        },
        "candidate": output_check(lambda: parent(actual, True), actual),
    }
    del production_parent
    rotations = []
    for global_seed in ROTATIONS:
        declared = _combine(DECLARED_SEED, global_seed)
        matrix = matrix_for(declared)
        row = {
            "global_seed": global_seed,
            "declared_seed": declared,
            "effective_seed": benchmark_input_seed(declared),
            "production": output_check(
                lambda matrix=matrix: parent(matrix, False), matrix
            ),
            "candidate": output_check(
                lambda matrix=matrix: parent(matrix, True), matrix
            ),
        }
        rotations.append(row)
        print(
            f"rotation={global_seed} production={passed(row['production'])} "
            f"candidate={passed(row['candidate'])}",
            flush=True,
        )
        del matrix
        require_hash(f"rotation_{global_seed}")

    strict_all = bool(
        stage_checks["bitwise_equal"]
        and all(passed(item) for item in actual_checks.values())
        and all(
            passed(row["production"]) and passed(row["candidate"])
            for row in rotations
        )
    )
    parent_timing = None
    if strict_all:
        parent_timing = alternating_pairs(
            lambda: parent(actual, False),
            lambda: parent(actual, True),
            PARENT_PAIRS,
            "parent",
        )
    parent_gate = bool(
        parent_timing is not None
        and parent_timing["paired_saving_median_ms"] >= PARENT_GATE_MS
    )
    decision = (
        "GO"
        if strict_all and parent_gate
        else ("REJECT_STRICT" if not strict_all else "NO_GO_PARENT_BELOW_0.2MS")
    )
    require_hash("finish")
    environment_after = environment_audit()
    result = {
        "experiment": "E655_e549_h64_replay64_current",
        "submission_sha256_before": EXPECTED_HASH,
        "submission_sha256_after": source_hash(),
        "submission_modified": False,
        "environment_before": environment_before,
        "environment_after": environment_after,
        "timing_method": (
            "time.perf_counter with default-stream synchronization before/after"
        ),
        "history_and_scope": history_map(),
        "stage_checks": stage_checks,
        "stage_timing": stage_timing,
        "actual_checks": actual_checks,
        "rotations": rotations,
        "strict_actual_and_four_rotations": strict_all,
        "parent_timing": parent_timing,
        "parent_gate": {
            "required_paired_saving_ms": PARENT_GATE_MS,
            "passed": parent_gate,
        },
        "decision": decision,
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print("FINAL_RESULT", flush=True)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
