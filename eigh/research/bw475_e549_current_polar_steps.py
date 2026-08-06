"""Current-production E549 tridiagonal-step / polar-step validation.

This experiment deliberately uses the E549 helpers already present in the
frozen submission.  It never imports the older E542 research wrapper.
"""

from __future__ import annotations

import contextlib
import functools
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

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import submission as sub
from reference import check_implementation, generate_input
from utils import clear_l2_cache


EXPECTED_HASH = "f848cb077ce3d387fbc38e733e722272a95bc8cadb3573d6d568a32a3afa7867"
RESULT_PATH = ROOT / "results/bw475_e549_current_polar_steps.json"
ACTUAL_EFFECTIVE_SEED = 770044
EXACT_SEEDS = tuple(ACTUAL_EFFECTIVE_SEED + 104729 * index for index in range(40))
MIXED_ROTATION_SEEDS = EXACT_SEEDS[:12]
BASELINE = (42, 2)
CANDIDATES = ((40, 2), (42, 1), (40, 1))
SCREEN_PAIRS = 20
METRIC_KEYS = (
    "scaled_eigen_residual",
    "scaled_reconstruction_residual",
    "scaled_diagonalization_residual",
    "scaled_orthogonality_residual",
)
GATES = {
    "scaled_eigen_residual": 200.0,
    "scaled_reconstruction_residual": 400.0,
    "scaled_orthogonality_residual": 100.0,
}


def source_hash() -> str:
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def assert_source(stage: str):
    current = source_hash()
    if current != EXPECTED_HASH:
        raise RuntimeError(
            f"submission source drift at {stage}: {current} != {EXPECTED_HASH}"
        )


def write_result(result):
    RESULT_PATH.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")


def parse_metrics(message: str):
    metrics = {}
    for key in METRIC_KEYS:
        match = re.search(rf"{key}=([0-9.eE+-]+)", message)
        if match is not None:
            metrics[key] = float(match.group(1))
    if not metrics:
        failed = re.search(r"scaled=([0-9.eE+-]+)", message)
        if failed is not None:
            value = float(failed.group(1))
            if message.startswith("A @ Q - Q @ diag(L)"):
                metrics["scaled_eigen_residual"] = value
            elif message.startswith("Q is not orthogonal enough"):
                metrics["scaled_orthogonality_residual"] = value
            elif message.startswith("Q @ diag(L) @ Q.T"):
                metrics["scaled_reconstruction_residual"] = value
    return metrics


def variant_name(variant):
    return f"tri{variant[0]}_polar{variant[1]}_high"


def queue_record():
    device = torch.cuda.current_device()
    current = int(torch.cuda.current_stream(device).cuda_stream)
    default = int(torch.cuda.default_stream(device).cuda_stream)
    if current != default:
        raise RuntimeError(f"non-default CUDA queue: {current} != {default}")
    props = torch.cuda.get_device_properties(device)
    return {
        "logical_index": device,
        "current_stream": current,
        "default_stream": default,
        "default_queue_verified": True,
        "name": props.name,
        "uuid": str(props.uuid),
        "pci_bus_id": f"0x{props.pci_bus_id:02x}",
    }


def foreign_gpu_processes(uuid):
    completed = subprocess.run(
        "nvidia-smi --query-compute-apps=pid,gpu_uuid,used_memory "
        "--format=csv,noheader,nounits",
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
            rows.append(
                {"pid": pid, "uuid": fields[1], "used_memory_mib": fields[2]}
            )
    return rows


def profile_masks(data):
    _, repeated, _, stats = sub._e094_fused_n1024_route(data)
    dynamic = stats[:, 3] / stats[:, 2].clamp_min(1.0e-30)
    ratio = stats[:, 0] / stats[:, 1].clamp_min(1.0e-30).sqrt()
    dense = (
        (dynamic > 1.0e3)
        & (dynamic < 1.0e6)
        & (ratio.abs() < 0.5)
    )
    clustered = (dynamic < 1.01) & (ratio > 1.0) & ~repeated
    repeated = repeated & ~(dense | clustered)
    exact = ~(dense | repeated | clustered)
    return dense, repeated, clustered, exact


def route_counts(data):
    dense, repeated, clustered, exact = profile_masks(data)
    return {
        "dense": int(dense.sum().item()),
        "repeated": int(repeated.sum().item()),
        "clustered": int(clustered.sum().item()),
        "exact": int(exact.sum().item()),
    }


@functools.cache
def tri_kernel(steps: int):
    if steps == 42:
        return sub._e549_tridiag1024_kernel()
    name = f"bw475_e549_tridiag_twisted1024_s{steps}"
    source = (
        sub._TRIDIAG_TWISTED512_SOURCE
        .replace("constexpr int N = 512;", "constexpr int N = 1024;")
        .replace("__launch_bounds__(512, 1)", "__launch_bounds__(1024, 1)")
        .replace(
            "for (int step = 0; step < 30; ++step)",
            f"for (int step = 0; step < {steps}; ++step)",
        )
        .replace("tridiag_twisted512", name)
    )
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source, name), name)


@torch.no_grad()
def tridiag_solve(matrix: torch.Tensor, steps: int):
    if steps == 42:
        return sub._e549_tridiag_solve1024(matrix)
    vectors = torch.empty_like(matrix)
    values = torch.empty(matrix.shape[:-1], device=matrix.device)
    workspace = torch.empty_like(matrix)
    tri_kernel(steps).launch(
        (matrix.shape[0], 1, 1),
        (1024, 1, 1),
        (matrix, vectors, values, workspace),
    )
    return vectors, values


@torch.no_grad()
def owned_exact_variant(matrix: torch.Tensor, variant):
    steps, polar_steps = variant
    if variant == BASELINE:
        return ORIGINAL_OWNED(matrix)
    band, panels = sub.dense_to_band32(
        matrix, precision="tf32", save_panels=True
    )
    tridiagonal, reflectors = sub._e549_band32_to_tridiagonal_n1024(band)
    vectors, values = tridiag_solve(tridiagonal, steps)
    previous = torch.get_float32_matmul_precision()
    try:
        torch.set_float32_matmul_precision("high")
        identity = torch.eye(1024, device=matrix.device).expand(
            matrix.shape[0], -1, -1
        )
        for _ in range(polar_steps):
            vectors = 0.5 * vectors @ (
                3.0 * identity - vectors.mT @ vectors
            )
    finally:
        torch.set_float32_matmul_precision(previous)
    vectors = sub._e549_sparse_wy1024_replay(vectors, reflectors)
    vectors = sub.dense_panel_backtransform(
        vectors, panels, precision="highest"
    )
    return vectors, values


ORIGINAL_OWNED = sub._e549_owned_exact1024


@contextlib.contextmanager
def patched_owned(variant):
    if variant == BASELINE:
        yield
        return
    previous = sub._e549_owned_exact1024

    def candidate(matrix):
        return owned_exact_variant(matrix, variant)

    sub._e549_owned_exact1024 = candidate
    try:
        yield
    finally:
        sub._e549_owned_exact1024 = previous


@torch.no_grad()
def run_parent(data, variant):
    with patched_owned(variant):
        return sub.custom_kernel(data)


@torch.no_grad()
def run_exact(data, variant):
    return owned_exact_variant(data, variant)


@torch.no_grad()
def traced_parent(data, variant):
    original_eigh = torch.linalg.eigh
    original_xsyev = sub._xsyev_batched_inplace
    trace = {
        "torch_linalg_eigh_shapes": [],
        "xsyev_shapes": [],
        "exception_count": 0,
    }

    def eigh(local, *args, **kwargs):
        trace["torch_linalg_eigh_shapes"].append(list(local.shape))
        return original_eigh(local, *args, **kwargs)

    def xsyev(local, *args, **kwargs):
        trace["xsyev_shapes"].append(list(local.shape))
        return original_xsyev(local, *args, **kwargs)

    torch.linalg.eigh = eigh
    sub._xsyev_batched_inplace = xsyev
    try:
        output = run_parent(data, variant)
    except Exception:
        trace["exception_count"] += 1
        raise
    finally:
        torch.linalg.eigh = original_eigh
        sub._xsyev_batched_inplace = original_xsyev
    trace["full_n1024_eigh_count"] = sum(
        len(shape) == 3 and shape[-2:] == [1024, 1024]
        for shape in trace["torch_linalg_eigh_shapes"]
    )
    trace["xsyev_count"] = len(trace["xsyev_shapes"])
    return output, trace


def check_output(data, output):
    good, message = check_implementation(data, output)
    return {
        "good": bool(good),
        "message": message,
        "metrics": parse_metrics(message),
    }


def check_parent(data, variant):
    try:
        output, trace = traced_parent(data, variant)
        record = check_output(data, output)
        record["trace"] = trace
        record["fallback_count"] = (
            trace["full_n1024_eigh_count"] + trace["xsyev_count"]
        )
        record["exception_count"] = 0
        record["passed"] = bool(
            record["good"] and record["fallback_count"] == 0
        )
        return record
    except Exception as error:
        torch.cuda.synchronize()
        return {
            "good": False,
            "message": "candidate raised",
            "metrics": {},
            "trace": None,
            "fallback_count": 0,
            "exception_count": 1,
            "passed": False,
            "error": f"{type(error).__name__}: {error}",
        }


def check_exact(data, variant):
    try:
        output = run_exact(data, variant)
        record = check_output(data, output)
        record.update(
            {
                "fallback_count": 0,
                "exception_count": 0,
                "passed": bool(record["good"]),
            }
        )
        return record
    except Exception as error:
        torch.cuda.synchronize()
        return {
            "good": False,
            "message": "candidate raised",
            "metrics": {},
            "fallback_count": 0,
            "exception_count": 1,
            "passed": False,
            "error": f"{type(error).__name__}: {error}",
        }


def timed_once(function):
    clear_l2_cache()
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    begin.record()
    output = function()
    end.record()
    end.synchronize()
    elapsed = float(begin.elapsed_time(end))
    del output
    return elapsed


@torch.no_grad()
def paired(baseline, candidate, pairs, label):
    for _ in range(3):
        baseline()
        candidate()
    torch.cuda.synchronize()
    baseline_samples = []
    candidate_samples = []
    deltas = []
    orders = []
    for index in range(pairs):
        if index % 2 == 0:
            order = "baseline,candidate"
            base = timed_once(baseline)
            cand = timed_once(candidate)
        else:
            order = "candidate,baseline"
            cand = timed_once(candidate)
            base = timed_once(baseline)
        baseline_samples.append(base)
        candidate_samples.append(cand)
        deltas.append(cand - base)
        orders.append(order)
        print(
            f"{label} pair={index + 1:02d}/{pairs} order={order} "
            f"base={base:.6f} cand={cand:.6f} delta={cand-base:+.6f}",
            flush=True,
        )
    base_median = statistics.median(baseline_samples)
    cand_median = statistics.median(candidate_samples)
    delta_median = statistics.median(deltas)
    return {
        "pairs": pairs,
        "orders": orders,
        "baseline_samples_ms": baseline_samples,
        "candidate_samples_ms": candidate_samples,
        "candidate_minus_baseline_ms": deltas,
        "baseline_median_ms": base_median,
        "candidate_median_ms": cand_median,
        "paired_delta_median_ms": delta_median,
        "paired_reduction_percent": 100.0 * (-delta_median) / base_median,
        "independent_reduction_percent": (
            100.0 * (base_median - cand_median) / base_median
        ),
        "candidate_faster_pairs": sum(delta < 0.0 for delta in deltas),
    }


def update_worst(worst, metrics, case):
    for key, value in metrics.items():
        previous = worst.get(key)
        if previous is None or value > previous["value"]:
            worst[key] = {"value": value, "case": case}


def safe_actual(record):
    metrics = record.get("metrics", {})
    return bool(
        record.get("passed")
        and metrics.get("scaled_eigen_residual", float("inf")) < 0.9 * GATES["scaled_eigen_residual"]
        and metrics.get("scaled_orthogonality_residual", float("inf")) < 0.9 * GATES["scaled_orthogonality_residual"]
    )


@torch.no_grad()
def main():
    assert_source("start")
    queue = queue_record()
    foreign = foreign_gpu_processes(queue["uuid"])
    if foreign:
        raise RuntimeError(f"assigned GPU is not exclusive: {foreign}")

    result = {
        "experiment": "BW475",
        "created_unix": time.time(),
        "submission_sha256_before": source_hash(),
        "device_and_queue": queue,
        "foreign_gpu_processes_before": foreign,
        "implementation_scope": (
            "current E549 production helpers; only _e549_owned_exact1024 is "
            "route-locally monkeypatched for candidate calls"
        ),
        "baseline": {
            "variant": variant_name(BASELINE),
            "settings": {"tri_steps": 42, "polar_steps": 2, "precision": "high"},
        },
        "candidates": {},
        "selected_variant": None,
        "exact_seed_records": [],
        "mixed_rotation_records": [],
        "decision": "RUNNING",
    }
    write_result(result)

    actual = generate_input(60, 1024, 2, ACTUAL_EFFECTIVE_SEED, "mixed")
    masks = profile_masks(actual)
    exact_data = actual[masks[3]].contiguous()
    result["actual"] = {
        "effective_seed": ACTUAL_EFFECTIVE_SEED,
        "declared_seed": ACTUAL_EFFECTIVE_SEED - 42,
        "route_counts": route_counts(actual),
        "exact_shape": list(exact_data.shape),
        "baseline_parent_check": check_parent(actual, BASELINE),
        "baseline_exact_check": check_exact(exact_data, BASELINE),
    }

    for variant in CANDIDATES:
        name = variant_name(variant)
        exact_check = check_exact(exact_data, variant)
        parent_check = check_parent(actual, variant)
        record = {
            "settings": {
                "tri_steps": variant[0],
                "polar_steps": variant[1],
                "precision": "high",
            },
            "actual_exact_check": exact_check,
            "actual_parent_check": parent_check,
            "actual_exact_performance": None,
            "actual_parent_performance": None,
        }
        if safe_actual(exact_check) and safe_actual(parent_check):
            record["actual_exact_performance"] = paired(
                lambda: run_exact(exact_data, BASELINE),
                lambda: run_exact(exact_data, variant),
                SCREEN_PAIRS,
                f"{name}/exact",
            )
            record["actual_parent_performance"] = paired(
                lambda: run_parent(actual, BASELINE),
                lambda: run_parent(actual, variant),
                SCREEN_PAIRS,
                f"{name}/parent",
            )
        result["candidates"][name] = record
        assert_source(f"after_{name}_screen")
        write_result(result)
        print(
            f"screen {name} exact={exact_check['passed']} "
            f"parent={parent_check['passed']} parent_perf={record['actual_parent_performance']}",
            flush=True,
        )

    eligible = []
    for variant in CANDIDATES:
        name = variant_name(variant)
        record = result["candidates"][name]
        performance = record["actual_parent_performance"]
        if (
            performance is not None
            and safe_actual(record["actual_exact_check"])
            and safe_actual(record["actual_parent_check"])
            and performance["paired_reduction_percent"] >= 0.5
        ):
            eligible.append((performance["paired_reduction_percent"], variant))
    if not eligible:
        result["decision"] = "REJECT_NO_ACTUAL_PARENT_GATE"
        result["submission_sha256_after"] = source_hash()
        write_result(result)
        return
    selected = max(eligible)[1]
    selected_name = variant_name(selected)
    result["selected_variant"] = selected_name
    result["selection_reason"] = "largest actual paired parent reduction among safe candidates"
    write_result(result)

    worst = {}
    fallback_count = 0
    exception_count = 0
    exact_pass = True
    for index, effective_seed in enumerate(EXACT_SEEDS):
        assert_source(f"exact_seed_{index}_before")
        data = generate_input(60, 1024, 2, effective_seed, "mixed")
        exact = profile_masks(data)[3]
        local = data[exact].contiguous()
        record = check_exact(local, selected)
        row = {
            "index": index,
            "effective_seed": effective_seed,
            "declared_seed": effective_seed - 42,
            "exact_count": int(exact.sum().item()),
            **record,
        }
        result["exact_seed_records"].append(row)
        fallback_count += record["fallback_count"]
        exception_count += record["exception_count"]
        exact_pass &= record["passed"]
        update_worst(worst, record["metrics"], f"exact_effective_seed_{effective_seed}")
        print(
            f"exact seed={index + 1:02d}/40 effective={effective_seed} "
            f"count={row['exact_count']} passed={record['passed']} {record['message']}",
            flush=True,
        )
        del local, data
        write_result(result)
        if not record["passed"]:
            break

    mixed_pass = True
    if exact_pass and len(result["exact_seed_records"]) == 40:
        for index, effective_seed in enumerate(MIXED_ROTATION_SEEDS):
            assert_source(f"mixed_seed_{index}_before")
            data = generate_input(60, 1024, 2, effective_seed, "mixed")
            record = check_parent(data, selected)
            row = {
                "index": index,
                "effective_seed": effective_seed,
                "declared_seed": effective_seed - 42,
                "route_counts": route_counts(data),
                **record,
            }
            result["mixed_rotation_records"].append(row)
            fallback_count += record["fallback_count"]
            exception_count += record["exception_count"]
            mixed_pass &= record["passed"]
            update_worst(worst, record["metrics"], f"mixed_effective_seed_{effective_seed}")
            print(
                f"mixed seed={index + 1:02d}/12 effective={effective_seed} "
                f"passed={record['passed']} {record['message']}",
                flush=True,
            )
            del data
            write_result(result)
            if not record["passed"]:
                break

    all_seeds_pass = bool(
        exact_pass
        and mixed_pass
        and len(result["exact_seed_records"]) == 40
        and len(result["mixed_rotation_records"]) == 12
    )
    eigen_safe = worst.get("scaled_eigen_residual", {"value": float("inf")})["value"] < 180.0
    orth_safe = worst.get("scaled_orthogonality_residual", {"value": float("inf")})["value"] < 90.0
    no_fallback_or_exception = fallback_count == 0 and exception_count == 0
    result["robustness_summary"] = {
        "exact_passed": sum(row["passed"] for row in result["exact_seed_records"]),
        "exact_required": 40,
        "mixed_passed": sum(row["passed"] for row in result["mixed_rotation_records"]),
        "mixed_required": 12,
        "all_seeds_pass": all_seeds_pass,
        "worst_metrics": worst,
        "gate_margins": {
            key: {
                "gate": gate,
                "worst": worst.get(key, {}).get("value"),
                "remaining": gate - worst[key]["value"] if key in worst else None,
                "fraction_used": worst[key]["value"] / gate if key in worst else None,
            }
            for key, gate in GATES.items()
        },
        "eigen_below_90_percent_gate": eigen_safe,
        "orth_below_90_percent_gate": orth_safe,
        "fallback_count": fallback_count,
        "exception_count": exception_count,
        "no_fallback_or_exception": no_fallback_or_exception,
    }

    parent_gate = result["candidates"][selected_name]["actual_parent_performance"][
        "paired_reduction_percent"
    ] >= 0.5
    promote = bool(
        parent_gate
        and all_seeds_pass
        and eigen_safe
        and orth_safe
        and no_fallback_or_exception
    )
    if promote:
        owned_line = inspect.getsourcelines(sub._e549_owned_exact1024)[1]
        kernel_line = inspect.getsourcelines(sub._e549_tridiag1024_kernel)[1]
        result["minimal_current_hash_patch_plan"] = {
            "required_submission_sha256": EXPECTED_HASH,
            "route_local_only": True,
            "tridiagonal_kernel_factory_line": kernel_line,
            "owned_exact_line": owned_line,
            "changes": [
                (
                    "change the E549 kernel symbol s42 and the generated bisection "
                    f"loop bound from 42 to {selected[0]}"
                    if selected[0] != 42
                    else "leave the E549 tridiagonal kernel unchanged at 42 steps"
                ),
                (
                    f"change only _e549_owned_exact1024 polar loop count from 2 to {selected[1]}"
                    if selected[1] != 2
                    else "leave the E549 owned-exact polar loop at 2"
                ),
            ],
            "unchanged": [
                "route_flags & 16 hook and mixed subgroup masks",
                "dense/repeated/clustered branches",
                "dense_to_band32 tf32 reduction",
                "E549 cluster4 band chase",
                "E549 sparse-WY replay 32/2/2",
                "highest dense-panel backtransform",
            ],
        }
    result["decision"] = "PROMOTE_MINIMAL_ROUTE_LOCAL_PATCH" if promote else "REJECT_ROBUSTNESS_GATE"
    assert_source("finish")
    result["submission_sha256_after"] = source_hash()
    result["submission_modified"] = False
    write_result(result)
    print(
        json.dumps(
            {
                "result": str(RESULT_PATH),
                "selected_variant": selected_name,
                "robustness_summary": result["robustness_summary"],
                "decision": result["decision"],
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
