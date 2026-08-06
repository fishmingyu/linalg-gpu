"""Research-only screen for deleting dense512 split320's final Newton step."""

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
from utils import clear_l2_cache


PREVIOUS_SCREEN_HASH = "4dc2a908b7d55e96a233c72fc714db4acdf4db8cbe240698d4860319f691cae7"
EXPECTED_HASH = "3404b42f3de90ce2ce672d66647e1fac8c788a4ce9d619b5e3f472982bc3a768"
EXPECTED_GPU_UUID = "GPU-b93c7d61-b899-bd80-69d8-ac05cd731b08"
DECLARED_SEED = 1029
ROTATIONS = (17, 5907, 99173, 20260703)
STAGE_PAIRS = 24
PARENT_PAIRS = 32
RESULT_PATH = ROOT / "results/e693_dense512_drop_inner_newton.json"
ORIGINAL_IMPL = sub._e083_split320_impl
ORIGINAL_FINITE_ROWS = sub._e083_finite_rows


def source_hash() -> str:
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def build_impl(name: str, *, drop_inner_newton: bool):
    source = inspect.getsource(ORIGINAL_IMPL)
    if source.count("_e083_split320_impl") != 2:
        raise RuntimeError("split320 function/recursive-call anchors changed")
    source = source.replace("_e083_split320_impl", name)
    newton = """    gram = vectors.mT @ vectors
    vectors = torch.baddbmm(
        vectors, vectors, gram, beta=1.5, alpha=-0.5
    )
"""
    if source.count(newton) != 1:
        raise RuntimeError("split320 inner Newton anchor changed")
    if drop_inner_newton:
        source = source.replace(newton, "", 1)
    failed = """        failed = ~finite
        if bool(failed.any().item()):
"""
    tracked = """        failed = ~finite
        if _E693_TRACK_INNER:
            _E693_INNER_EVENTS.append({
                "batch": int(projected.shape[0]),
                "failed": failed.detach().clone(),
            })
        if bool(failed.any().item()):
"""
    if source.count(failed) != 1:
        raise RuntimeError("split320 finite fallback anchor changed")
    source = source.replace(failed, tracked, 1)
    namespace = dict(sub.__dict__)
    namespace["_E693_TRACK_INNER"] = False
    namespace["_E693_INNER_EVENTS"] = []
    exec(compile(source, __file__, "exec"), namespace)
    return namespace[name]


PRODUCTION_PROBE = build_impl(
    "_e693_production_split320_impl", drop_inner_newton=False
)
CANDIDATE_IMPL = build_impl(
    "_e693_candidate_split320_impl", drop_inner_newton=True
)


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
        raise RuntimeError("E693 requires CUDA_VISIBLE_DEVICES=1")
    device = torch.cuda.current_device()
    props = torch.cuda.get_device_properties(device)
    observed_uuid = "GPU-" + str(props.uuid)
    if observed_uuid != EXPECTED_GPU_UUID:
        raise RuntimeError(f"wrong GPU at {stage}: {observed_uuid}")
    current = int(torch.cuda.current_stream(device).cuda_stream)
    default = int(torch.cuda.default_stream(device).cuda_stream)
    if current != default:
        raise RuntimeError(f"non-default stream at {stage}: {current} != {default}")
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
    continuous = result.get("continuous_hash_drift", [])
    row = {
        "stage": stage,
        "sha256": observed,
        "matches": observed == EXPECTED_HASH,
        "continuous_drift_seen": bool(continuous),
    }
    result.setdefault("hash_watchdog", []).append(row)
    if observed != EXPECTED_HASH or continuous:
        raise RuntimeError(
            f"submission.py drift at {stage}: observed={observed}, continuous={continuous}"
        )


@contextlib.contextmanager
def patched_impl(function):
    sub._e083_split320_impl = function
    try:
        yield
    finally:
        sub._e083_split320_impl = ORIGINAL_IMPL


@torch.no_grad()
def parent(data: torch.Tensor, function):
    with patched_impl(function):
        return sub.custom_kernel(data)


def indices(mask: torch.Tensor) -> list[int]:
    return torch.nonzero(mask, as_tuple=False)[:, 0].cpu().tolist()


def implementation_globals(function):
    wrapped = getattr(function, "__wrapped__", None)
    if wrapped is None:
        raise RuntimeError("expected torch.no_grad-wrapped split320 implementation")
    return wrapped.__globals__


@torch.no_grad()
def parent_with_triggers(data: torch.Tensor, function):
    globals_ = implementation_globals(function)
    globals_["_E693_INNER_EVENTS"].clear()
    globals_["_E693_TRACK_INNER"] = True
    outer_events: list[torch.Tensor] = []

    def tracked_finite_rows(vectors, values):
        finite = ORIGINAL_FINITE_ROWS(vectors, values)
        outer_events.append(finite.detach().clone())
        return finite

    sub._e083_split320_impl = function
    sub._e083_finite_rows = tracked_finite_rows
    try:
        output = sub.custom_kernel(data)
        torch.cuda.synchronize()
    finally:
        sub._e083_split320_impl = ORIGINAL_IMPL
        sub._e083_finite_rows = ORIGINAL_FINITE_ROWS
        globals_["_E693_TRACK_INNER"] = False

    inner_events = globals_["_E693_INNER_EVENTS"]
    if len(inner_events) != 1:
        raise RuntimeError(f"expected one fast inner event, got {len(inner_events)}")
    if not 1 <= len(outer_events) <= 2:
        raise RuntimeError(f"expected one or two outer finite scans, got {len(outer_events)}")
    inner_safe = indices(inner_events[0]["failed"])
    outer_safe = indices(~outer_events[0])
    if len(outer_events) == 2:
        if len(outer_events[1]) != len(outer_safe):
            raise RuntimeError("safe finite mask does not match fast failure count")
        local_exact = indices(~outer_events[1])
        exact = [outer_safe[index] for index in local_exact]
    else:
        exact = []
    trigger = {
        "inner_safe_rows": inner_safe,
        "outer_safe_rows": outer_safe,
        "exact_fallback_rows": exact,
        "inner_safe_count": len(inner_safe),
        "outer_safe_count": len(outer_safe),
        "exact_fallback_count": len(exact),
    }
    return output, trigger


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
    production, production_triggers = parent_with_triggers(data, PRODUCTION_PROBE)
    production_check = output_check(data, production)
    del production
    candidate, candidate_triggers = parent_with_triggers(data, CANDIDATE_IMPL)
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


@torch.no_grad()
def capture_projected(data: torch.Tensor) -> torch.Tensor:
    captured = []
    original_split = sub._e083_split320

    def wrapper(projected):
        captured.append(projected.detach().clone())
        return original_split(projected)

    sub._e083_split320 = wrapper
    try:
        output = sub.custom_kernel(data)
        del output
        torch.cuda.synchronize()
    finally:
        sub._e083_split320 = original_split
    if len(captured) != 1:
        raise RuntimeError(f"expected one dense512 split call, got {len(captured)}")
    return captured[0]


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
        "experiment": "E693 dense512 delete split320 inner Newton",
        "expected_submission_sha256": EXPECTED_HASH,
        "source_attribution": {
            "previous_screen_sha256": PREVIOUS_SCREEN_HASH,
            "current_sha256": EXPECTED_HASH,
            "intervening_production_change": (
                "E688 deletes the unrelated lapack_even_manual inner Newton; "
                "the E083 dense512 implementation and candidate anchor are unchanged"
            ),
        },
        "submission_modified": False,
        "candidate": {
            "deleted": "split320 n320 gram plus baddbmm Newton update",
            "retained": [
                "dense512 outer full-n512 Newton",
                "split320 safe rerun",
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
    actual = None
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
        projected = capture_projected(actual)
        watchdog(result, "captured_projected")
        result["captured_projected_shape"] = list(projected.shape)
        result["stage24"] = paired(
            lambda: ORIGINAL_IMPL(projected, skip_first_checkpoint=True),
            lambda: CANDIDATE_IMPL(projected, skip_first_checkpoint=True),
            STAGE_PAIRS,
            "stage24",
            result,
        )
        result["parent32"] = paired(
            lambda: parent(actual, ORIGINAL_IMPL),
            lambda: parent(actual, CANDIDATE_IMPL),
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
            "safe_fallback_trigger_sets_equivalent": trigger_equivalent,
            "parent_paired_saving_at_least_0_5ms": (
                parent_stats["paired_saving_median_ms"] >= 0.5
            ),
            "parent_wins_at_least_24_of_32": (
                parent_stats["candidate_faster_pairs"] >= 24
            ),
        }
        result["decision"] = (
            "PROMOTE"
            if all(result["gate"].values())
            else "NO_GO_STRICT_FINITE_OR_TRIGGER_EQUIVALENCE"
            if not result["actual_plus_four_rotations_passed"]
            else "NO_GO_PARENT_GATE"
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
        sub._e083_split320_impl = ORIGINAL_IMPL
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
