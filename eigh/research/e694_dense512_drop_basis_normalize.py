"""Research-only deletion of dense512's pre-complete-QR normalization."""

from __future__ import annotations

import contextlib
import hashlib
import inspect
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import threading
import time

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import submission as sub
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.e693_dense512_drop_inner_newton import (
    PRODUCTION_PROBE as SPLIT_PROBE,
    implementation_globals,
)
from utils import clear_l2_cache


EXPECTED_HASH = "3404b42f3de90ce2ce672d66647e1fac8c788a4ce9d619b5e3f472982bc3a768"
EXPECTED_GPU_UUID = "GPU-b93c7d61-b899-bd80-69d8-ac05cd731b08"
DECLARED_SEED = 1029
ROTATIONS = (17, 5907, 99173, 20260703)
STAGE_PAIRS = 24
PARENT_PAIRS = 32
RESULT_PATH = ROOT / "results/e694_dense512_drop_basis_normalize.json"
ORIGINAL_DENSE_IMPL = sub._e083_dense512_impl
ORIGINAL_SPLIT_IMPL = sub._e083_split320_impl
ORIGINAL_FINITE_ROWS = sub._e083_finite_rows


def source_hash() -> str:
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def build_candidate():
    source = inspect.getsource(ORIGINAL_DENSE_IMPL).replace(
        "def _e083_dense512_impl(",
        "def _e694_dense512_impl_drop_basis_normalize(",
        1,
    )
    anchor = "        basis = normalize_columns_(basis)\n"
    if source.count(anchor) != 1:
        raise RuntimeError("dense512 basis normalization anchor changed")
    namespace = dict(sub.__dict__)
    exec(compile(source.replace(anchor, "", 1), __file__, "exec"), namespace)
    return namespace["_e694_dense512_impl_drop_basis_normalize"]


CANDIDATE_DENSE_IMPL = build_candidate()


def matrix_for(rotation: int | None):
    declared = DECLARED_SEED if rotation is None else _combine(DECLARED_SEED, rotation)
    return (
        generate_input(
            640, 512, 2, benchmark_input_seed(declared), "dense"
        ),
        declared,
    )


def foreign_gpu_processes() -> list[dict[str, object]]:
    text = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-compute-apps=gpu_uuid,pid,process_name,used_memory",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    rows = []
    for line in text.splitlines():
        fields = [item.strip() for item in line.split(",", 3)]
        if len(fields) != 4 or fields[0] != EXPECTED_GPU_UUID:
            continue
        if int(fields[1]) != os.getpid():
            rows.append(
                {
                    "gpu_uuid": fields[0],
                    "pid": int(fields[1]),
                    "process_name": fields[2],
                    "used_memory_mib": fields[3],
                }
            )
    return rows


def environment_audit(stage: str) -> dict[str, object]:
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "1":
        raise RuntimeError("E694 requires CUDA_VISIBLE_DEVICES=1")
    device = torch.cuda.current_device()
    props = torch.cuda.get_device_properties(device)
    observed_uuid = "GPU-" + str(props.uuid)
    if observed_uuid != EXPECTED_GPU_UUID:
        raise RuntimeError(f"wrong GPU at {stage}: {observed_uuid}")
    current = int(torch.cuda.current_stream(device).cuda_stream)
    default = int(torch.cuda.default_stream(device).cuda_stream)
    if current != default:
        raise RuntimeError(f"non-default stream at {stage}")
    foreign = foreign_gpu_processes()
    if foreign:
        raise RuntimeError(f"GPU1 not exclusive at {stage}: {foreign}")
    return {
        "stage": stage,
        "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "logical_device": device,
        "name": props.name,
        "uuid": observed_uuid,
        "current_stream": current,
        "default_stream": default,
        "default_stream_verified": True,
        "foreign_processes": foreign,
    }


def watchdog(result: dict[str, object], stage: str) -> None:
    observed = source_hash()
    drift = result.get("continuous_hash_drift", [])
    result.setdefault("hash_watchdog", []).append(
        {
            "stage": stage,
            "sha256": observed,
            "matches": observed == EXPECTED_HASH,
            "continuous_drift_seen": bool(drift),
        }
    )
    if observed != EXPECTED_HASH or drift:
        raise RuntimeError(
            f"submission.py drift at {stage}: observed={observed}, drift={drift}"
        )


@contextlib.contextmanager
def patched_dense(function):
    sub._e083_dense512_impl = function
    try:
        yield
    finally:
        sub._e083_dense512_impl = ORIGINAL_DENSE_IMPL


@torch.no_grad()
def parent(data: torch.Tensor, function):
    with patched_dense(function):
        return sub.custom_kernel(data)


def indices(mask: torch.Tensor) -> list[int]:
    return torch.nonzero(mask, as_tuple=False)[:, 0].cpu().tolist()


@torch.no_grad()
def parent_with_triggers(data: torch.Tensor, dense_function):
    split_globals = implementation_globals(SPLIT_PROBE)
    split_globals["_E693_INNER_EVENTS"].clear()
    split_globals["_E693_TRACK_INNER"] = True
    outer_events: list[torch.Tensor] = []

    def tracked_finite_rows(vectors, values):
        finite = ORIGINAL_FINITE_ROWS(vectors, values)
        outer_events.append(finite.detach().clone())
        return finite

    sub._e083_dense512_impl = dense_function
    sub._e083_split320_impl = SPLIT_PROBE
    sub._e083_finite_rows = tracked_finite_rows
    try:
        output = sub.custom_kernel(data)
        torch.cuda.synchronize()
    finally:
        sub._e083_dense512_impl = ORIGINAL_DENSE_IMPL
        sub._e083_split320_impl = ORIGINAL_SPLIT_IMPL
        sub._e083_finite_rows = ORIGINAL_FINITE_ROWS
        split_globals["_E693_TRACK_INNER"] = False

    inner_events = split_globals["_E693_INNER_EVENTS"]
    if len(inner_events) != 1:
        raise RuntimeError(f"expected one inner event, got {len(inner_events)}")
    if not 1 <= len(outer_events) <= 2:
        raise RuntimeError(f"expected one/two outer scans, got {len(outer_events)}")
    inner_safe = indices(inner_events[0]["failed"])
    outer_safe = indices(~outer_events[0])
    if len(outer_events) == 2:
        local_exact = indices(~outer_events[1])
        exact = [outer_safe[index] for index in local_exact]
    else:
        exact = []
    return output, {
        "inner_safe_rows": inner_safe,
        "outer_safe_rows": outer_safe,
        "exact_fallback_rows": exact,
        "inner_safe_count": len(inner_safe),
        "outer_safe_count": len(outer_safe),
        "exact_fallback_count": len(exact),
    }


def output_check(data: torch.Tensor, output) -> dict[str, object]:
    checked = check_implementation(data, output)
    finite = bool(
        torch.isfinite(output[0]).all().item()
        and torch.isfinite(output[1]).all().item()
    )
    return {
        "checker": [bool(checked[0]), checked[1]],
        "strict": bool(checked[0]),
        "all_finite": finite,
    }


@torch.no_grad()
def correctness_case(data: torch.Tensor, rotation: int | None, declared: int):
    production, production_triggers = parent_with_triggers(
        data, ORIGINAL_DENSE_IMPL
    )
    production_check = output_check(data, production)
    del production
    candidate, candidate_triggers = parent_with_triggers(
        data, CANDIDATE_DENSE_IMPL
    )
    candidate_check = output_check(data, candidate)
    del candidate
    torch.cuda.synchronize()
    trigger_equal = {
        key: production_triggers[key] == candidate_triggers[key]
        for key in (
            "inner_safe_rows",
            "outer_safe_rows",
            "exact_fallback_rows",
        )
    }
    return {
        "rotation": rotation,
        "declared_seed": declared,
        "effective_seed": benchmark_input_seed(declared),
        "production": production_check,
        "candidate": candidate_check,
        "production_triggers": production_triggers,
        "candidate_triggers": candidate_triggers,
        "trigger_sets_equal": trigger_equal,
        "all_trigger_sets_equal": all(trigger_equal.values()),
        "passed": bool(
            production_check["strict"]
            and production_check["all_finite"]
            and candidate_check["strict"]
            and candidate_check["all_finite"]
            and all(trigger_equal.values())
        ),
    }


def elapsed(function) -> float:
    clear_l2_cache()
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    begin.record()
    output = function()
    end.record()
    end.synchronize()
    value = float(begin.elapsed_time(end))
    del output
    return value


def paired(production, candidate, pairs: int, label: str, result: dict[str, object]):
    for function in (production, candidate, candidate, production):
        output = function()
        del output
    torch.cuda.synchronize()
    old, new, savings, orders = [], [], [], []
    for pair_index in range(pairs):
        arms = (("production", production), ("candidate", candidate))
        if pair_index % 2:
            arms = tuple(reversed(arms))
        row = {}
        for name, function in arms:
            row[name] = elapsed(function)
        old.append(row["production"])
        new.append(row["candidate"])
        savings.append(row["production"] - row["candidate"])
        orders.append(",".join(name for name, _ in arms))
        print(
            f"{label} pair={pair_index + 1:02d}/{pairs} "
            f"production={row['production']:.6f} "
            f"candidate={row['candidate']:.6f} "
            f"saving={savings[-1]:+.6f}",
            flush=True,
        )
        watchdog(result, f"{label}_{pair_index + 1}")
        if pair_index % 8 == 7:
            foreign = foreign_gpu_processes()
            if foreign:
                raise RuntimeError(f"GPU1 lost exclusivity during {label}: {foreign}")
    return {
        "pairs": pairs,
        "production_median_ms": statistics.median(old),
        "candidate_median_ms": statistics.median(new),
        "paired_saving_median_ms": statistics.median(savings),
        "candidate_faster_pairs": sum(value > 0.0 for value in savings),
        "production_samples_ms": old,
        "candidate_samples_ms": new,
        "paired_savings_ms": savings,
        "orders": orders,
    }


@torch.no_grad()
def main():
    result: dict[str, object] = {
        "experiment": "E694 dense512 delete pre-complete-QR basis normalization",
        "expected_submission_sha256": EXPECTED_HASH,
        "submission_modified": False,
        "candidate": {
            "deleted": "basis = normalize_columns_(basis)",
            "next_operation": "mixed_qr_active(basis.contiguous(), complete=True)",
            "retained": [
                "split320 inner solver and Newton",
                "dense512 outer full-n512 Newton",
                "dense512 final finite safe/exact fallback",
            ],
        },
        "rotations": list(ROTATIONS),
        "stage_pairs": STAGE_PAIRS,
        "parent_pairs": PARENT_PAIRS,
        "continuous_hash_drift": [],
        "decision": "RUNNING",
    }
    stop = threading.Event()

    def continuous_watchdog():
        while not stop.wait(0.25):
            try:
                observed = source_hash()
            except Exception as exc:
                result["continuous_hash_drift"].append(
                    {"error": repr(exc), "time": time.time()}
                )
                return
            if observed != EXPECTED_HASH:
                result["continuous_hash_drift"].append(
                    {"sha256": observed, "time": time.time()}
                )
                return

    thread = threading.Thread(target=continuous_watchdog, daemon=True)
    error = None
    try:
        watchdog(result, "pre")
        result["environment_before"] = environment_audit("before")
        thread.start()
        actual, actual_declared = matrix_for(None)
        screens = []
        for rotation in (None, *ROTATIONS):
            if rotation is None:
                data, declared = actual, actual_declared
            else:
                data, declared = matrix_for(rotation)
            row = correctness_case(data, rotation, declared)
            screens.append(row)
            print(
                f"screen rotation={rotation} passed={row['passed']} "
                f"candidate_strict={row['candidate']['strict']} "
                f"finite={row['candidate']['all_finite']} "
                f"triggers_equal={row['all_trigger_sets_equal']}",
                flush=True,
            )
            watchdog(result, f"screen_{rotation}")
            if rotation is not None:
                del data
        result["screens"] = screens
        result["actual_plus_four_rotations_passed"] = bool(
            len(screens) == 5 and all(row["passed"] for row in screens)
        )
        result["stage24"] = paired(
            lambda: ORIGINAL_DENSE_IMPL(actual, safe_split=False),
            lambda: CANDIDATE_DENSE_IMPL(actual, safe_split=False),
            STAGE_PAIRS,
            "stage24",
            result,
        )
        result["parent32"] = paired(
            lambda: parent(actual, ORIGINAL_DENSE_IMPL),
            lambda: parent(actual, CANDIDATE_DENSE_IMPL),
            PARENT_PAIRS,
            "parent32",
            result,
        )
        parent_stats = result["parent32"]
        trigger_equivalent = all(
            row["all_trigger_sets_equal"] for row in screens
        )
        result["gate"] = {
            "actual_plus_four_strict_finite": result[
                "actual_plus_four_rotations_passed"
            ],
            "safe_rerun_masks_equivalent": trigger_equivalent,
            "parent_paired_saving_at_least_0_3ms": (
                parent_stats["paired_saving_median_ms"] >= 0.3
            ),
            "parent_wins_at_least_24_of_32": (
                parent_stats["candidate_faster_pairs"] >= 24
            ),
        }
        result["decision"] = (
            "PROMOTE" if all(result["gate"].values()) else "NO_GO"
        )
        watchdog(result, "post")
        result["environment_after"] = environment_audit("after")
    except Exception as exc:
        error = exc
        result["decision"] = "ABORT"
        result["error"] = f"{type(exc).__name__}: {exc}"
        print(result["error"], flush=True)
    finally:
        stop.set()
        if thread.is_alive():
            thread.join(timeout=1.0)
        sub._e083_dense512_impl = ORIGINAL_DENSE_IMPL
        sub._e083_split320_impl = ORIGINAL_SPLIT_IMPL
        sub._e083_finite_rows = ORIGINAL_FINITE_ROWS
        result["submission_sha256_at_write"] = source_hash()
        RESULT_PATH.write_text(json.dumps(result, indent=2) + "\n")
        print(
            json.dumps(
                {
                    "decision": result["decision"],
                    "actual_plus_four": result.get(
                        "actual_plus_four_rotations_passed"
                    ),
                    "stage24": result.get("stage24"),
                    "parent32": result.get("parent32"),
                    "gate": result.get("gate"),
                    "hash": result["submission_sha256_at_write"],
                    "result": str(RESULT_PATH),
                },
                indent=2,
            ),
            flush=True,
        )
    if error is not None:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
