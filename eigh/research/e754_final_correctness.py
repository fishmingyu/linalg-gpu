"""Source-locked official correctness and global-rotation validation."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import submission as sub
from benchmarks.bench_eigh import OFFICIAL_TEST_CASES
from eval import _combine
from reference import check_implementation, generate_input
from utils import set_seed


EXPECTED_HASH = "3350675f156a630c98212569821c9c645307b58d6191337df87d9b100b08ca9d"
EXPECTED_GPU_UUID = "1a3926c2-7fb0-74c6-559b-f515e8514813"
GLOBAL_SEEDS = (17, 5907, 99173, 20260703)


def source_hash() -> str:
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def assert_hash(stage: str) -> None:
    observed = source_hash()
    if observed != EXPECTED_HASH:
        raise RuntimeError(f"source drift at {stage}: {observed}")


def gpu_processes() -> list[dict]:
    command = (
        "nvidia-smi --query-compute-apps=gpu_uuid,pid,process_name,used_memory "
        "--format=csv,noheader,nounits"
    )
    completed = subprocess.run(
        command,
        shell=True,
        check=True,
        text=True,
        capture_output=True,
    )
    rows = []
    for line in completed.stdout.splitlines():
        fields = [field.strip() for field in line.split(",")]
        if len(fields) != 4:
            continue
        uuid, pid, process_name, used_memory = fields
        if uuid.removeprefix("GPU-") != EXPECTED_GPU_UUID:
            continue
        rows.append({
            "uuid": uuid,
            "pid": int(pid),
            "process_name": process_name,
            "used_memory_mib": int(used_memory),
        })
    return rows


def environment(stage: str) -> dict:
    assert_hash(stage)
    device = torch.cuda.current_device()
    properties = torch.cuda.get_device_properties(device)
    current = int(torch.cuda.current_stream(device).cuda_stream)
    default = int(torch.cuda.default_stream(device).cuda_stream)
    if str(properties.uuid) != EXPECTED_GPU_UUID:
        raise RuntimeError(f"wrong physical GPU: {properties.uuid}")
    if current != default:
        raise RuntimeError("non-default CUDA stream")
    processes = gpu_processes()
    foreign = [row for row in processes if row["pid"] != os.getpid()]
    if foreign:
        raise RuntimeError(f"foreign GPU0 processes at {stage}: {foreign}")
    return {
        "stage": stage,
        "logical_index": device,
        "name": properties.name,
        "uuid": str(properties.uuid),
        "current_stream": current,
        "default_stream": default,
        "compute_processes": processes,
        "foreign_processes": foreign,
    }


def clone(value):
    return value.clone() if isinstance(value, torch.Tensor) else value


def run_case(case, seed: int) -> tuple[bool, str]:
    data = generate_input(case.batch, case.n, case.cond, seed, case.case)
    try:
        output = sub.custom_kernel(clone(data))
        return check_implementation(data, output)
    finally:
        del data


def write(path: Path, result: dict) -> None:
    path.write_text(json.dumps(result, indent=2) + "\n")


def official(output: Path) -> None:
    set_seed(42)
    result = {
        "experiment": "E754 final official39",
        "submission_sha256": EXPECTED_HASH,
        "environment_start": environment("official_start"),
        "rows": [],
        "decision": "RUNNING",
    }
    write(output, result)
    for index, case in enumerate(OFFICIAL_TEST_CASES):
        assert_hash(f"official_before_{index}")
        try:
            good, message = run_case(case, case.seed)
            error = None
        except Exception as exception:
            good = False
            message = f"{type(exception).__name__}: {exception}"
            error = repr(exception)
        assert_hash(f"official_after_{index}")
        row = {
            "index": index,
            "label": case.label,
            "batch": case.batch,
            "n": case.n,
            "cond": case.cond,
            "seed": case.seed,
            "case": case.case,
            "status": "pass" if good else "fail",
            "correctness": bool(good),
            "message": message,
            "error": error,
        }
        result["rows"].append(row)
        print(f"{index + 1:02d}/39 {case.label} {row['status']}", flush=True)
        if index % 8 == 7:
            result.setdefault("environment_checkpoints", []).append(
                environment(f"official_checkpoint_{index + 1}")
            )
        write(output, result)
        torch.cuda.empty_cache()
    passed = sum(row["correctness"] for row in result["rows"])
    result["summary"] = {
        "passed": passed,
        "total": len(result["rows"]),
        "failures": len(result["rows"]) - passed,
    }
    result["environment_finish"] = environment("official_finish")
    result["submission_sha256_at_finish"] = source_hash()
    result["decision"] = "PASS" if passed == 39 else "FAIL"
    write(output, result)
    if result["decision"] != "PASS":
        raise SystemExit(1)


def rotations(output: Path) -> None:
    set_seed(42)
    result = {
        "experiment": "E754 final four global seed rotations",
        "submission_sha256": EXPECTED_HASH,
        "environment_start": environment("rotations_start"),
        "global_seeds": list(GLOBAL_SEEDS),
        "rows": [],
        "decision": "RUNNING",
    }
    write(output, result)
    ordinal = 0
    for global_seed in GLOBAL_SEEDS:
        seed_row = {
            "global_seed": global_seed,
            "passed": 0,
            "total": len(OFFICIAL_TEST_CASES),
            "failures": [],
        }
        for index, case in enumerate(OFFICIAL_TEST_CASES):
            assert_hash(f"rotation_{global_seed}_before_{index}")
            combined_seed = _combine(case.seed, global_seed)
            try:
                good, message = run_case(case, combined_seed)
                error = None
            except Exception as exception:
                good = False
                message = f"{type(exception).__name__}: {exception}"
                error = repr(exception)
            assert_hash(f"rotation_{global_seed}_after_{index}")
            if good:
                seed_row["passed"] += 1
            else:
                seed_row["failures"].append({
                    "index": index,
                    "label": case.label,
                    "base_seed": case.seed,
                    "combined_seed": combined_seed,
                    "message": message,
                    "error": error,
                })
            ordinal += 1
            if ordinal % 8 == 0:
                result.setdefault("environment_checkpoints", []).append(
                    environment(f"rotations_checkpoint_{ordinal}")
                )
            torch.cuda.empty_cache()
        result["rows"].append(seed_row)
        print(
            f"global_seed={global_seed} passed={seed_row['passed']}/39 "
            f"failures={len(seed_row['failures'])}",
            flush=True,
        )
        write(output, result)
    passed = sum(row["passed"] for row in result["rows"])
    result["summary"] = {
        "passed": passed,
        "total": 4 * len(OFFICIAL_TEST_CASES),
        "failures": 4 * len(OFFICIAL_TEST_CASES) - passed,
    }
    result["environment_finish"] = environment("rotations_finish")
    result["submission_sha256_at_finish"] = source_hash()
    result["decision"] = "PASS" if passed == 156 else "FAIL"
    write(output, result)
    if result["decision"] != "PASS":
        raise SystemExit(1)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("official", "rotations"), required=True)
    parser.add_argument("--json-out", type=Path, required=True)
    args = parser.parse_args()
    assert_hash("startup")
    if args.phase == "official":
        official(args.json_out)
    else:
        rotations(args.json_out)


if __name__ == "__main__":
    main()
