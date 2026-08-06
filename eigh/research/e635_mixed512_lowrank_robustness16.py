"""Broader correctness campaign for the E635 certificate-removal candidate.

This is a research-only source-derived candidate.  It does not edit
``submission.py``, does not time kernels, and uses only the default stream.
"""

from __future__ import annotations

import ast
import contextlib
import hashlib
import inspect
import json
import os
from pathlib import Path
import subprocess
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import submission as sub
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed


EXPECTED_HASH = (
    "35397bead23b7e68d7a81a4339291e96439402c897f2afa1b7f8cd0298e11831"
)
EXPECTED_GPU3_UUID = "d48750bd-4fd9-e0cc-f722-20f4efab25bf"
OUTPUT = ROOT / "results/e635_mixed512_lowrank_robustness16.json"
DECLARED_SEED = 770001
# Fresh seeds only: small integers, power-of-two boundaries, and large values.
GLOBAL_SEEDS = (
    0,
    1,
    2,
    3,
    7,
    15,
    255,
    256,
    257,
    65535,
    65536,
    65537,
    1_000_003,
    1_000_000_007,
    2_147_483_647,
    4_294_967_295,
)
ORIGINAL_LOW = sub._e212_mixed_lowrank512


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
        raise RuntimeError(
            f"wrong GPU3 UUID: expected {EXPECTED_GPU3_UUID}, got {uuid}"
        )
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
        raise RuntimeError(f"foreign processes on GPU3: {foreign}")

    tree = ast.parse(Path(__file__).read_text())
    forbidden = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        name = ast.unparse(node.func)
        if name in ("torch.cuda.Stream", "torch.cuda.stream", "torch.cuda.Event"):
            forbidden.append(name)
    if forbidden:
        raise RuntimeError(f"forbidden CUDA API calls: {forbidden}")
    return {
        "logical_index": device,
        "name": props.name,
        "uuid": uuid,
        "current_stream": current,
        "default_stream": default,
        "default_stream_verified": True,
        "foreign_compute_processes": foreign,
        "forbidden_cuda_api_calls": forbidden,
    }


def build_candidate():
    source = inspect.getsource(ORIGINAL_LOW)
    if source.count("def _e212_mixed_lowrank512(") != 1:
        raise RuntimeError("lowrank function anchor changed")
    source = source.replace(
        "def _e212_mixed_lowrank512(",
        "def e635_mixed_lowrank512_robustness(",
        1,
    )
    old = '''        return _certify_eigh_output(
            data,
            vectors,
            values,
            windows=(
                (1, 4, -8, 8),
                (7, 16, -4, 4),
                (5, 8, -8, 8),
                (13, 16, -4, 4),
                (1, 1, -40, 0),
            ),
            eigen_margin=0.90,
        )'''
    if source.count(old) != 1:
        raise RuntimeError("lowrank certificate return block changed")
    source = source.replace(old, "        return vectors, values", 1)
    namespace = {}
    exec(source, sub.__dict__, namespace)
    return namespace["e635_mixed_lowrank512_robustness"]


CANDIDATE_LOW = build_candidate()


@contextlib.contextmanager
def low_variant(candidate: bool):
    sub._e212_mixed_lowrank512 = CANDIDATE_LOW if candidate else ORIGINAL_LOW
    try:
        yield
    finally:
        sub._e212_mixed_lowrank512 = ORIGINAL_LOW


@torch.no_grad()
def parent(matrix: torch.Tensor, candidate: bool):
    with low_variant(candidate):
        return sub.custom_kernel(matrix)


def matrix_for(declared_seed: int):
    return generate_input(
        640,
        512,
        2,
        benchmark_input_seed(declared_seed),
        "mixed",
    )


def lowrank_group(matrix: torch.Tensor):
    mask = sub.mixed_profile_masks(matrix)["lowrank"]
    return matrix[mask].contiguous(), int(mask.sum().item())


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


def check_passed(result: dict) -> bool:
    return bool(result["checker"][0] and result["all_finite"])


def write_result(result: dict) -> None:
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")


@torch.no_grad()
def main() -> None:
    require_hash("start")
    environment_before = environment_audit()
    result = {
        "experiment": "E635_mixed512_lowrank_robustness16",
        "submission_sha256_before": EXPECTED_HASH,
        "submission_sha256_after": None,
        "submission_modified": False,
        "environment_before": environment_before,
        "environment_after": None,
        "timing_performed": False,
        "global_seeds": list(GLOBAL_SEEDS),
        "seed_classes": {
            "small": list(GLOBAL_SEEDS[:6]),
            "power_of_two_edges": list(GLOBAL_SEEDS[6:12]),
            "large": list(GLOBAL_SEEDS[12:]),
        },
        "candidate_scope": (
            "only remove the final outer _certify_eigh_output return block "
            "inside _e212_mixed_lowrank512"
        ),
        "rows": [],
        "all_passed": False,
        "decision": "RUNNING",
    }
    write_result(result)

    for index, global_seed in enumerate(GLOBAL_SEEDS, start=1):
        declared = _combine(DECLARED_SEED, global_seed)
        matrix = matrix_for(declared)
        lowrank, count = lowrank_group(matrix)
        row = {
            "index": index,
            "global_seed": global_seed,
            "declared_seed": declared,
            "effective_seed": benchmark_input_seed(declared),
            "lowrank_count": count,
            "stage_production": output_check(
                lambda lowrank=lowrank: ORIGINAL_LOW(lowrank), lowrank
            ),
            "stage_candidate": output_check(
                lambda lowrank=lowrank: CANDIDATE_LOW(lowrank), lowrank
            ),
            "parent_production": output_check(
                lambda matrix=matrix: parent(matrix, False), matrix
            ),
            "parent_candidate": output_check(
                lambda matrix=matrix: parent(matrix, True), matrix
            ),
        }
        row["passed"] = all(
            check_passed(row[name])
            for name in (
                "stage_production",
                "stage_candidate",
                "parent_production",
                "parent_candidate",
            )
        )
        result["rows"].append(row)
        require_hash(f"seed_{global_seed}")
        result["submission_sha256_after"] = source_hash()
        write_result(result)
        print(
            f"seed={global_seed} class_index={index:02d}/{len(GLOBAL_SEEDS)} "
            f"lowrank_count={count} "
            f"stage_prod={check_passed(row['stage_production'])} "
            f"stage_cand={check_passed(row['stage_candidate'])} "
            f"parent_prod={check_passed(row['parent_production'])} "
            f"parent_cand={check_passed(row['parent_candidate'])}",
            flush=True,
        )
        del lowrank, matrix
        if not row["passed"]:
            result["decision"] = "FAIL_FAST"
            result["failed_seed"] = global_seed
            result["environment_after"] = environment_audit()
            write_result(result)
            print("FAILURE_RESULT", flush=True)
            print(json.dumps(row, indent=2), flush=True)
            raise RuntimeError(f"robustness failure at global seed {global_seed}")

    result["all_passed"] = True
    result["decision"] = "PASS_16_OF_16"
    result["submission_sha256_after"] = source_hash()
    result["environment_after"] = environment_audit()
    require_hash("finish")
    write_result(result)
    print("FINAL_RESULT", flush=True)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
