"""Validate the two integrated production targets on frozen 3104f2f4.

This harness never patches or writes ``submission.py``.  It runs the actual
dense512 and mixed1024 benchmark inputs in one process, checks every scored
output, and records pre/mid/post source-hash watchdog observations.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
from time import time

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


EXPECTED_HASH = "3104f2f4fb026a5e649568bf6e438c8b573ad50008c0a87d37e970666f6a6c54"
EXPECTED_VISIBLE_GPU = "3"
EXPECTED_GPU_UUID = "d48750bd-4fd9-e0cc-f722-20f4efab25bf"
OUTPUT = ROOT / "results/e663_integrated_targets_3104f2f4.json"
REPEATS = 8


def source_hash() -> str:
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def watchdog(result: dict, stage: str) -> None:
    observed = source_hash()
    row = {
        "stage": stage,
        "sha256": observed,
        "unix_time": time(),
        "matches_expected": observed == EXPECTED_HASH,
    }
    result.setdefault("hash_watchdog", []).append(row)
    print(
        f"hash_watchdog stage={stage} sha256={observed} "
        f"match={row['matches_expected']}",
        flush=True,
    )
    if observed != EXPECTED_HASH:
        raise RuntimeError(
            f"submission drift at {stage}: expected {EXPECTED_HASH}, got {observed}"
        )


def environment_audit() -> dict:
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible != EXPECTED_VISIBLE_GPU:
        raise RuntimeError(
            f"expected CUDA_VISIBLE_DEVICES={EXPECTED_VISIBLE_GPU}, got {visible!r}"
        )
    device = torch.cuda.current_device()
    props = torch.cuda.get_device_properties(device)
    uuid = str(props.uuid)
    if uuid != EXPECTED_GPU_UUID:
        raise RuntimeError(f"wrong GPU UUID: expected {EXPECTED_GPU_UUID}, got {uuid}")
    current = int(torch.cuda.current_stream(device).cuda_stream)
    default = int(torch.cuda.default_stream(device).cuda_stream)
    if current != default:
        raise RuntimeError(f"non-default CUDA stream: {current} != {default}")

    completed = subprocess.run(
        [
            "nvidia-smi",
            "--query-compute-apps=pid,gpu_uuid,used_memory",
            "--format=csv,noheader,nounits",
        ],
        check=True,
        capture_output=True,
        text=True,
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
        raise RuntimeError(f"foreign processes on physical GPU3: {foreign}")
    return {
        "cuda_visible_devices": visible,
        "logical_device": device,
        "name": props.name,
        "uuid": uuid,
        "current_stream": current,
        "default_stream": default,
        "default_stream_verified": True,
        "foreign_compute_processes": foreign,
    }


def integration_markers() -> dict:
    replay = inspect.getsource(sub._e549_sparse_wy1024_replay)
    clustered = inspect.getsource(sub._e549_clustered1024)
    dense = inspect.getsource(sub._e083_dense512)
    dense_impl = inspect.getsource(sub._e083_dense512_impl)
    finite = inspect.getsource(sub._e083_finite_rows)
    markers = {
        "h64_operator_workspace": "64, 64" in replay,
        "replay64_grid16": "(batch, 16)" in replay and "block_cols=64" in replay,
        "clustered_risk_subset_strong_range_repair": (
            "matrix[risk].contiguous()" in clustered and "strong_range=True" in clustered
        ),
        "dense_final_finite_scan": "_e083_finite_rows(vectors, values)" in dense,
        "dense_safe_subset_retry": "safe_split=True" in dense,
        "dense_exact_last_resort": "torch.linalg.eigh" in dense,
        "dense_safe_split_disables_skip": (
            "skip_first_checkpoint=False" in dense_impl
        ),
        "dense_finite_scan_block8192": "block = 8192" in finite,
    }
    if not all(markers.values()):
        raise RuntimeError(f"missing integrated production marker(s): {markers}")
    return markers


@torch.no_grad()
def finite_output(output) -> dict:
    q, values = output
    q_finite = bool(torch.isfinite(q).all().item())
    values_finite = bool(torch.isfinite(values).all().item())
    return {
        "q": q_finite,
        "values": values_finite,
        "all": q_finite and values_finite,
    }


@torch.no_grad()
def one_call(matrix: torch.Tensor) -> tuple[object, float]:
    clear_l2_cache()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    output = sub.custom_kernel(matrix)
    end.record()
    end.synchronize()
    return output, float(start.elapsed_time(end))


@torch.no_grad()
def validate_target(label: str, matrix: torch.Tensor) -> dict:
    print(f"target={label} warmup_start", flush=True)
    warmup = sub.custom_kernel(matrix)
    torch.cuda.synchronize()
    warmup_finite = finite_output(warmup)
    warmup_checker = check_implementation(matrix, warmup)
    del warmup
    print(
        f"target={label} warmup finite={warmup_finite['all']} "
        f"checker={warmup_checker[0]}",
        flush=True,
    )

    rows = []
    for index in range(1, REPEATS + 1):
        output, elapsed_ms = one_call(matrix)
        finite = finite_output(output)
        checker = check_implementation(matrix, output)
        row = {
            "run": index,
            "elapsed_ms": elapsed_ms,
            "finite": finite,
            "checker": [bool(checker[0]), checker[1]],
            "passed": bool(finite["all"] and checker[0]),
        }
        rows.append(row)
        print(
            f"target={label} run={index}/{REPEATS} elapsed_ms={elapsed_ms:.6f} "
            f"finite={finite['all']} checker={checker[0]}",
            flush=True,
        )
        del output

    samples = [row["elapsed_ms"] for row in rows]
    result = {
        "same_process_repeats": REPEATS,
        "warmup": {
            "finite": warmup_finite,
            "checker": [bool(warmup_checker[0]), warmup_checker[1]],
            "passed": bool(warmup_finite["all"] and warmup_checker[0]),
        },
        "mean_ms": statistics.fmean(samples),
        "median_ms": statistics.median(samples),
        "min_ms": min(samples),
        "max_ms": max(samples),
        "all_finite": all(row["finite"]["all"] for row in rows),
        "all_checkers_pass": all(row["checker"][0] for row in rows),
        "passed_runs": sum(row["passed"] for row in rows),
        "rows": rows,
    }
    result["passed"] = bool(
        result["warmup"]["passed"]
        and result["passed_runs"] == REPEATS
    )
    print(
        f"target={label} mean_ms={result['mean_ms']:.6f} "
        f"passed_runs={result['passed_runs']}/{REPEATS}",
        flush=True,
    )
    return result


def main() -> None:
    result = {
        "experiment": "E663 integrated dense512 guard and mixed1024 target validation",
        "submission_sha256_expected": EXPECTED_HASH,
        "timing_method": (
            "CUDA events around production custom_kernel only; clear_l2_cache before "
            "each scored call; same process; checker and finite scan outside timing"
        ),
        "repeats": REPEATS,
    }
    exit_error = None
    try:
        watchdog(result, "pre")
        result["environment_before"] = environment_audit()
        result["integration_markers"] = integration_markers()

        dense_seed = benchmark_input_seed(1029)
        dense = generate_input(640, 512, 2, dense_seed, "dense")
        result["dense512"] = {
            "declared_seed": 1029,
            "effective_seed": dense_seed,
            "shape": list(dense.shape),
            **validate_target("dense512_actual", dense),
        }
        del dense
        torch.cuda.empty_cache()
        watchdog(result, "mid")

        mixed_seed = benchmark_input_seed(770002)
        mixed = generate_input(60, 1024, 2, mixed_seed, "mixed")
        result["mixed1024"] = {
            "declared_seed": 770002,
            "effective_seed": mixed_seed,
            "shape": list(mixed.shape),
            **validate_target("mixed1024_actual", mixed),
        }
        del mixed
        torch.cuda.empty_cache()
        watchdog(result, "post")
        result["environment_after"] = environment_audit()
        result["decision"] = (
            "PASS"
            if result["dense512"]["passed"] and result["mixed1024"]["passed"]
            else "FAIL_CORRECTNESS_OR_FINITE"
        )
    except Exception as error:
        exit_error = error
        result["decision"] = "ABORT"
        result["error"] = f"{type(error).__name__}: {error}"
        print(result["error"], flush=True)
    finally:
        result["submission_sha256_at_write"] = source_hash()
        OUTPUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(
            json.dumps(
                {
                    "decision": result["decision"],
                    "dense512_mean_ms": result.get("dense512", {}).get("mean_ms"),
                    "mixed1024_mean_ms": result.get("mixed1024", {}).get("mean_ms"),
                    "submission_sha256_at_write": result["submission_sha256_at_write"],
                },
                indent=2,
            ),
            flush=True,
        )
    if exit_error is not None or result["decision"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
