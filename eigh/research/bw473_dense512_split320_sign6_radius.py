"""Delete one E083 n320 sign iteration with a tighter radius.

Only homogeneous dense512 currently calls ``_e083_split320``.  The mixed512
dense subgroup uses the owned exact n320 solver, so it is audited as zero
coverage and is neither changed nor credited with performance improvement.
"""

from __future__ import annotations

import contextlib
import hashlib
import inspect
import json
import os
from pathlib import Path
import re
import statistics
import subprocess
import sys
import time
from typing import Any

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import eval as evaluator
import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


EXPECTED_HASH = "55c90e01631c9d5ddc9fc08efe2d3986c323768b36d1131fd12e9d5207c58c1d"
RESULT_PATH = ROOT / "results/bw473_dense512_split320_sign6_radius.json"
DENSE_DECLARED_SEED = 1029
MIXED_DECLARED_SEED = 770001
RADIUS_FACTORS = (1.0, 0.9, 0.8)
REQUIRED_ROTATIONS = 12
ROTATION_POOL = (
    1,
    17,
    257,
    4099,
    313,
    2027,
    5907,
    7919,
    65537,
    99173,
    104729,
    999983,
    31415927,
    20260703,
    42,
    123,
    4567,
    8191,
    32771,
    99991,
    131071,
    524287,
)
METRIC_KEYS = (
    "scaled_eigen_residual",
    "scaled_reconstruction_residual",
    "scaled_diagonalization_residual",
    "scaled_orthogonality_residual",
)
CHECKER_GATES = {
    "scaled_eigen_residual": 200.0,
    "scaled_reconstruction_residual": 400.0,
    "scaled_orthogonality_residual": 100.0,
}


SOURCE = inspect.getsource(sub._e083_split320)
RADIUS_LINE = "    radius = radius.clamp_min(1.0e-20) * 1.2\n"
SIGN_LOOP = "    for _ in range(7):\n"
if SOURCE.count(RADIUS_LINE) != 1 or SOURCE.count(SIGN_LOOP) != 1:
    raise RuntimeError("E083 radius/sign template changed")


def compile_variant(radius_factor: float):
    suffix = str(radius_factor).replace(".", "p")
    name = f"_bw473_e083_split320_radius{suffix}_sign6"
    source = SOURCE.replace("def _e083_split320(", f"def {name}(", 1)
    source = source.replace(
        RADIUS_LINE,
        f"    radius = radius.clamp_min(1.0e-20) * {radius_factor!r}\n",
        1,
    ).replace(SIGN_LOOP, "    for _ in range(6):\n", 1)
    namespace = dict(sub.__dict__)
    exec(source, namespace)
    return namespace[name]


VARIANTS = {factor: compile_variant(factor) for factor in RADIUS_FACTORS}


def source_hash() -> str:
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def assert_default_queue() -> dict:
    device = torch.cuda.current_device()
    current = int(torch.cuda.current_stream(device).cuda_stream)
    default = int(torch.cuda.default_stream(device).cuda_stream)
    if current != default:
        raise RuntimeError(f"non-default CUDA queue: {current} != {default}")
    return {"current": current, "default": default, "verified": True}


def device_record() -> dict:
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    return {
        "logical_index": torch.cuda.current_device(),
        "name": props.name,
        "uuid": str(props.uuid),
        "pci_bus_id": f"0x{props.pci_bus_id:02x}",
    }


def parse_metrics(message: str) -> dict[str, float]:
    result = {}
    for key in METRIC_KEYS:
        match = re.search(rf"{key}=([0-9.eE+-]+)", message)
        if match is None:
            raise RuntimeError(f"checker message missing {key}: {message}")
        result[key] = float(match.group(1))
    return result


def matrix(case: str, declared_seed: int):
    return generate_input(
        640,
        512,
        2,
        benchmark_input_seed(declared_seed),
        case,
    )


def write_result(result: dict[str, Any]):
    RESULT_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULT_PATH.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")


@contextlib.contextmanager
def patched_split(function, track: bool = False):
    original = sub._e083_split320
    coverage = {"calls": 0, "shapes": []}

    def wrapper(projected: torch.Tensor):
        coverage["calls"] += 1
        if track:
            coverage["shapes"].append(list(projected.shape))
        return function(projected)

    sub._e083_split320 = wrapper
    try:
        yield coverage
    finally:
        sub._e083_split320 = original


@torch.no_grad()
def parent(data: torch.Tensor, function, *, track: bool):
    eigh_shapes = []
    original_eigh = torch.linalg.eigh

    def counted_eigh(local, *args, **kwargs):
        eigh_shapes.append(list(local.shape))
        return original_eigh(local, *args, **kwargs)

    if track:
        torch.linalg.eigh = counted_eigh
    try:
        with patched_split(function, track=track) as coverage:
            output = sub.custom_kernel(data)
    finally:
        if track:
            torch.linalg.eigh = original_eigh
    coverage = dict(coverage)
    coverage["torch_linalg_eigh_shapes"] = eigh_shapes
    coverage["no_full_exact512"] = not any(
        len(shape) == 3 and shape[-2:] == [512, 512]
        for shape in eigh_shapes
    ) if track else None
    return output, coverage


@torch.no_grad()
def capture_projected(data: torch.Tensor):
    captured = {"value": None}
    original = sub._e083_split320

    def wrapper(projected: torch.Tensor):
        captured["value"] = projected.clone()
        return original(projected)

    with patched_split(wrapper):
        # patched_split would otherwise add a second wrapper; call the parent
        # with the direct capture wrapper as its selected split function.
        output, coverage = parent(data, wrapper, track=False)
    del output
    torch.cuda.synchronize()
    if captured["value"] is None:
        raise RuntimeError("homogeneous dense512 did not call E083 split320")
    return captured["value"], coverage


@torch.no_grad()
def capture_projected_simple(data: torch.Tensor):
    captured = {"value": None}
    original = sub._e083_split320

    def wrapper(projected: torch.Tensor):
        captured["value"] = projected.clone()
        return original(projected)

    sub._e083_split320 = wrapper
    try:
        output = sub.custom_kernel(data)
        del output
        torch.cuda.synchronize()
    finally:
        sub._e083_split320 = original
    if captured["value"] is None:
        raise RuntimeError("homogeneous dense512 did not expose projected320")
    return captured["value"]


@torch.no_grad()
def mixed_zero_coverage(data: torch.Tensor) -> dict:
    split_calls = {"value": 0}
    dense_capture = {"shape": None}
    original_split = sub._e083_split320
    original_dense = sub.mixed_dense_fast

    def counted_split(projected: torch.Tensor):
        split_calls["value"] += 1
        return original_split(projected)

    def captured_dense(local: torch.Tensor, *, hybrid_solver=None):
        dense_capture["shape"] = list(local.shape)
        return original_dense(local, hybrid_solver=hybrid_solver)

    sub._e083_split320 = counted_split
    sub.mixed_dense_fast = captured_dense
    try:
        output = sub.custom_kernel(data)
        del output
        torch.cuda.synchronize()
    finally:
        sub._e083_split320 = original_split
        sub.mixed_dense_fast = original_dense
    return {
        "captured_dense_subgroup_shape": dense_capture["shape"],
        "e083_split320_calls": split_calls["value"],
        "current_backend": "truncated_range_eigh(projected_solver='owned320')",
        "candidate_applies": split_calls["value"] > 0,
    }


@torch.no_grad()
def stable_domain(projected: torch.Tensor) -> dict:
    batch, n, _ = projected.shape
    trace_center = projected.diagonal(dim1=-2, dim2=-1).mean(dim=-1)
    lanczos_median, lower, upper = sub._e188_fused_n320_lanczos3(projected)
    scale = torch.maximum(lower.abs(), upper.abs()).clamp_min(1.0e-20)
    center = torch.where(
        (lower >= -1.0e-2 * scale) | (upper <= 1.0e-2 * scale),
        lanczos_median,
        trace_center,
    )
    eigenvalues = torch.linalg.eigvalsh(projected)
    distance = torch.maximum(
        (eigenvalues - center[:, None]).abs().amax(dim=1),
        torch.zeros((batch,), device=projected.device),
    )
    base_radius = torch.maximum((lower - center).abs(), (upper - center).abs())
    rows = {}
    for factor in RADIUS_FACTORS:
        normalized_max = distance / (factor * base_radius.clamp_min(1.0e-20))
        rows[str(factor)] = {
            "normalized_abs_eigenvalue_max": float(normalized_max.amax().item()),
            "normalized_abs_eigenvalue_batch_median": float(normalized_max.median().item()),
            "inside_newton_sqrt3_domain": bool(
                normalized_max.amax().item() < 3.0**0.5
            ),
        }
    return rows


def timed_once(function) -> float:
    clear_l2_cache()
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    begin.record()
    function()
    end.record()
    end.synchronize()
    return float(begin.elapsed_time(end))


@torch.no_grad()
def paired(production, candidate, pairs: int) -> dict:
    for _ in range(3):
        production()
        candidate()
    torch.cuda.synchronize()
    production_samples = []
    candidate_samples = []
    deltas = []
    orders = []
    for pair_index in range(pairs):
        if pair_index % 2 == 0:
            order = "production,candidate"
            p = timed_once(production)
            c = timed_once(candidate)
        else:
            order = "candidate,production"
            c = timed_once(candidate)
            p = timed_once(production)
        production_samples.append(p)
        candidate_samples.append(c)
        deltas.append(c - p)
        orders.append(order)
        print(
            f"pair {pair_index + 1:02d}/{pairs} {order} "
            f"production={p:.6f} candidate={c:.6f} delta={c-p:+.6f}",
            flush=True,
        )
    p_median = statistics.median(production_samples)
    c_median = statistics.median(candidate_samples)
    d_median = statistics.median(deltas)
    return {
        "pairs": pairs,
        "production_samples_ms": production_samples,
        "candidate_samples_ms": candidate_samples,
        "paired_candidate_minus_production_ms": deltas,
        "orders": orders,
        "production_median_ms": p_median,
        "candidate_median_ms": c_median,
        "paired_delta_median_ms": d_median,
        "independent_reduction_percent": 100.0 * (p_median - c_median) / p_median,
        "paired_reduction_percent": 100.0 * (-d_median) / p_median,
        "candidate_faster_pairs": sum(delta < 0.0 for delta in deltas),
    }


def foreign_gpu_processes(uuid: str) -> list[dict]:
    completed = subprocess.run(
        "nvidia-smi --query-compute-apps=pid,gpu_uuid,used_memory --format=csv,noheader,nounits",
        shell=True,
        check=True,
        text=True,
        capture_output=True,
    )
    rows = []
    for line in completed.stdout.splitlines():
        fields = [field.strip() for field in line.split(",")]
        if len(fields) < 3 or fields[1] != uuid:
            continue
        pid = int(fields[0])
        if pid != os.getpid():
            rows.append({"pid": pid, "uuid": fields[1], "used_memory_mib": fields[2]})
    return rows


@torch.no_grad()
def correctness_record(data: torch.Tensor, function) -> dict:
    try:
        output, coverage = parent(data, function, track=True)
        good, message = check_implementation(data, output)
        metrics = parse_metrics(message) if good else {}
        valid = bool(
            good
            and coverage["calls"] == 1
            and coverage["no_full_exact512"]
        )
        return {
            "good": bool(good),
            "message": message,
            "metrics": metrics,
            "coverage": coverage,
            "no_fallback": coverage["no_full_exact512"],
            "passed": valid,
        }
    except Exception as error:
        torch.cuda.synchronize()
        return {
            "good": False,
            "message": "candidate raised",
            "metrics": {},
            "coverage": None,
            "no_fallback": False,
            "passed": False,
            "error": f"{type(error).__name__}: {error}",
        }


@torch.no_grad()
def main():
    if source_hash() != EXPECTED_HASH:
        raise RuntimeError(f"submission changed: {source_hash()}")
    queue = assert_default_queue()
    device = device_record()
    dense = matrix("dense", DENSE_DECLARED_SEED)
    projected = capture_projected_simple(dense)
    mixed = matrix("mixed", MIXED_DECLARED_SEED)
    zero_coverage = mixed_zero_coverage(mixed)
    del mixed

    production_raw = sub._e083_split320(projected)
    raw_good, raw_message = check_implementation(projected, production_raw)
    domain = stable_domain(projected)
    screens = {}
    eligible = []
    for factor in RADIUS_FACTORS:
        function = VARIANTS[factor]
        raw_output = None
        try:
            raw_output = function(projected)
            raw_pass, raw_text = check_implementation(projected, raw_output)
            finite = bool(
                torch.isfinite(raw_output[0]).all().item()
                and torch.isfinite(raw_output[1]).all().item()
            )
            raw_error = None
        except Exception as error:
            torch.cuda.synchronize()
            raw_pass = False
            raw_text = "candidate raised during raw split"
            finite = False
            raw_error = f"{type(error).__name__}: {error}"
        actual = (
            correctness_record(dense, function)
            if raw_error is None and finite
            else {
                "good": False,
                "message": "not run because raw split failed",
                "metrics": {},
                "coverage": None,
                "no_fallback": False,
                "passed": False,
            }
        )
        passed = bool(raw_pass and finite and actual["passed"])
        screens[str(factor)] = {
            "radius_factor": factor,
            "sign_iterations": 6,
            "raw_split": {
                "good": bool(raw_pass),
                "message": raw_text,
                "metrics": parse_metrics(raw_text) if raw_pass else {},
                "finite": finite,
                "error": raw_error,
            },
            "parent_actual": actual,
            "eligible": passed,
        }
        print(
            f"screen radius={factor} raw={raw_pass} parent={actual['passed']} "
            f"{actual['message']}",
            flush=True,
        )
        if passed:
            eligible.append(factor)
        if raw_output is not None:
            del raw_output

    # The largest passing radius is the most conservative Lanczos-bound use.
    selected = max(eligible, default=None)
    result = {
        "experiment": "BW473",
        "created_unix": time.time(),
        "submission_sha256": source_hash(),
        "device": device,
        "queue": queue,
        "scope": {
            "homogeneous_dense512_e083_coverage": True,
            "mixed512_current_coverage": zero_coverage,
            "mixed_backend_changed": False,
            "submission_modified": False,
        },
        "prior_art_audit": {
            "test_dense512_ablations": (
                "defines sign6 only at production radius1.2 but has no saved result"
            ),
            "geometric_radius_sweep": "different n352 route; not applicable",
            "same_sign6_tight_radius_prior_result_found": False,
        },
        "captured_projected_shape": list(projected.shape),
        "stable_domain": domain,
        "production_raw_split": {
            "good": bool(raw_good),
            "message": raw_message,
            "metrics": parse_metrics(raw_message) if raw_good else {},
        },
        "actual_screens": screens,
        "selected_radius": selected,
        "rotation_campaign": None,
        "raw_timing": None,
        "parent_timing": None,
    }
    if selected is None:
        result["decision"] = "REJECT_SIGN6_TIGHT_RADIUS_ACTUAL"
        write_result(result)
        print(json.dumps({"decision": result["decision"], "result": str(RESULT_PATH)}, indent=2))
        return

    selected_function = VARIANTS[selected]
    actual_metrics = screens[str(selected)]["parent_actual"]["metrics"]
    worst = {
        key: {"value": value, "case": "actual"}
        for key, value in actual_metrics.items()
    }
    accepted = []
    exclusions = []
    records = []
    for attempted_index, global_seed in enumerate(ROTATION_POOL):
        if len(accepted) >= REQUIRED_ROTATIONS:
            break
        declared = evaluator._combine(DENSE_DECLARED_SEED, global_seed)
        rotated = matrix("dense", declared)
        baseline = correctness_record(rotated, sub._e083_split320)
        if not baseline["passed"]:
            exclusions.append(
                {
                    "attempted_index": attempted_index,
                    "global_seed": global_seed,
                    "declared_seed": declared,
                    "effective_seed": benchmark_input_seed(declared),
                    "baseline": baseline,
                    "reason": "production baseline failed",
                }
            )
            print(f"baseline exclusion global_seed={global_seed}", flush=True)
            del rotated
            continue
        candidate_record = correctness_record(rotated, selected_function)
        row = {
            "global_seed": global_seed,
            "declared_seed": declared,
            "effective_seed": benchmark_input_seed(declared),
            "baseline": baseline,
            "candidate": candidate_record,
        }
        records.append(row)
        print(
            f"rotation accepted={len(accepted) + int(candidate_record['passed']):02d}/"
            f"{REQUIRED_ROTATIONS} global_seed={global_seed} "
            f"passed={candidate_record['passed']} {candidate_record['message']}",
            flush=True,
        )
        if not candidate_record["passed"]:
            result["rotation_campaign"] = {
                "passed": False,
                "accepted": accepted,
                "records": records,
                "baseline_exclusions": exclusions,
            }
            result["decision"] = "REJECT_SIGN6_ROTATION"
            write_result(result)
            return
        accepted.append(global_seed)
        for key, value in candidate_record["metrics"].items():
            if value > worst[key]["value"]:
                worst[key] = {"value": value, "case": f"rotation_{global_seed}"}
        del rotated
    if len(accepted) != REQUIRED_ROTATIONS:
        raise RuntimeError("rotation pool exhausted")
    margins = {}
    for key, gate in CHECKER_GATES.items():
        value = worst[key]["value"]
        margins[key] = {
            "gate": gate,
            "worst": value,
            "remaining": gate - value,
            "fraction_used": value / gate,
            "case": worst[key]["case"],
        }
    result["rotation_campaign"] = {
        "passed": True,
        "actual_plus_rotations": 1 + len(accepted),
        "accepted": accepted,
        "records": records,
        "baseline_exclusions": exclusions,
        "worst_metrics": worst,
        "checker_gate_margins": margins,
    }
    write_result(result)

    foreign = foreign_gpu_processes(device["uuid"])
    if foreign:
        raise RuntimeError(f"GPU2 not exclusive: {foreign}")
    result["foreign_gpu_processes_before_timing"] = foreign
    result["raw_timing"] = paired(
        lambda: sub._e083_split320(projected),
        lambda: selected_function(projected),
        32,
    )
    result["parent_timing"] = paired(
        lambda: parent(dense, sub._e083_split320, track=False)[0],
        lambda: parent(dense, selected_function, track=False)[0],
        32,
    )
    parent_reduction = result["parent_timing"]["paired_reduction_percent"]
    passed_gate = bool(
        parent_reduction >= 0.5
        and result["parent_timing"]["independent_reduction_percent"] >= 0.0
    )
    result["parent_gate_percent"] = 0.5
    result["parent_gate_passed"] = passed_gate
    result["decision"] = (
        "PROMOTE_HOMOGENEOUS_DENSE512_ONLY"
        if passed_gate
        else "REJECT_BELOW_0.5_PERCENT_PARENT_GATE"
    )
    write_result(result)
    print(
        json.dumps(
            {
                "result": str(RESULT_PATH),
                "selected_radius": selected,
                "raw_timing": result["raw_timing"],
                "parent_timing": result["parent_timing"],
                "decision": result["decision"],
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
