"""Audit a cheap E083 checkpoint-pivot guard for skip-first CQR.

The checkpoint-1 Cholesky factor already exists.  Its diagonal ratio cleanly
separates observed skip-first collapses (~2e-15) from the normal population
(>=1.8e-3).  This candidate flags ratio < 3e-3, conservatively covering the
low-pivot tail, and reruns only those matrices with the full first CQR.

Research only; no production edit and no auxiliary CUDA stream.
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

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import submission as sub
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.bw491_dense512_checkpoint_complement_screen import candidate_split
from utils import clear_l2_cache


EXPECTED_HASH = "35397bead23b7e68d7a81a4339291e96439402c897f2afa1b7f8cd0298e11831"
RESULT_PATH = ROOT / "results/bw497_dense512_pivot_guard_audit.json"
EXPERIMENT = "BW497_dense512_pivot_guard_audit"
DECLARED_SEED = 1029
ROTATIONS = (17, 5907, 99173, 20260703)
PIVOT_RATIO_THRESHOLD = 3.0e-3
STAGE_PAIRS = 24
PARENT_PAIRS = 32
CURRENT = sub._e083_split320
ORIGINAL_POTRF = sub._e083_potrf160
RISK_LOG = []


def source_hash():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def assert_hash(stage):
    observed = source_hash()
    if observed != EXPECTED_HASH:
        raise RuntimeError(f"source drift at {stage}: {observed}")


def foreign_processes(uuid):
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
    rows = []
    for line in completed.stdout.splitlines():
        fields = [field.strip() for field in line.split(",")]
        if len(fields) >= 3 and fields[1] == uuid and int(fields[0]) != os.getpid():
            rows.append(fields)
    return rows


def matrix_for(declared):
    return generate_input(
        640, 512, 2, benchmark_input_seed(declared), "dense"
    )


@contextlib.contextmanager
def capture_first_factor(container):
    state = {"call": 0}

    def wrapped(gram, ridge):
        lower = ORIGINAL_POTRF(gram, ridge)
        if state["call"] == 0:
            container["lower"] = lower
        state["call"] += 1
        return lower

    sub._e083_potrf160 = wrapped
    try:
        yield
    finally:
        sub._e083_potrf160 = ORIGINAL_POTRF


@torch.no_grad()
def safe(projected):
    return sub._e083_split320_impl(
        projected, skip_first_checkpoint=False
    )


@torch.no_grad()
def guarded(projected):
    captured = {}
    with capture_first_factor(captured):
        vectors, values = candidate_split(
            projected,
            checkpoint_mode="skip_first",
            complement_mode="householder",
        )
    diagonal = captured["lower"].diagonal(dim1=-2, dim2=-1)
    minimum = diagonal.amin(dim=-1)
    maximum = diagonal.amax(dim=-1).clamp_min(1.0e-30)
    ratio = minimum / maximum
    risk = (~torch.isfinite(ratio)) | (ratio < PIVOT_RATIO_THRESHOLD)
    risk_count = int(risk.sum().item())
    RISK_LOG.append(risk_count)
    if risk_count:
        safe_vectors, safe_values = safe(projected[risk].contiguous())
        vectors = vectors.clone()
        values = values.clone()
        vectors[risk] = safe_vectors
        values[risk] = safe_values
    return vectors, values


@contextlib.contextmanager
def patched(function):
    sub._e083_split320 = function
    try:
        yield
    finally:
        sub._e083_split320 = CURRENT


def parent(data, function):
    with patched(function):
        return sub.custom_kernel(data)


@torch.no_grad()
def capture_projected(data):
    captured = {}

    def wrapper(projected):
        captured["projected"] = projected.detach().clone()
        return CURRENT(projected)

    output = parent(data, wrapper)
    del output
    torch.cuda.synchronize()
    return captured["projected"]


def elapsed(function):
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


def paired(production, candidate, pairs, labels=("safe", "guarded")):
    for function in (production, candidate, candidate, production):
        output = function()
        del output
    torch.cuda.synchronize()
    old_name, new_name = labels
    samples = {old_name: [], new_name: []}
    savings = []
    for pair in range(pairs):
        order = (
            ((old_name, production), (new_name, candidate))
            if pair % 2 == 0
            else ((new_name, candidate), (old_name, production))
        )
        local = {}
        for name, function in order:
            local[name] = elapsed(function)
            samples[name].append(local[name])
        savings.append(local[old_name] - local[new_name])
    old_median = statistics.median(samples[old_name])
    new_median = statistics.median(samples[new_name])
    paired_saving = statistics.median(savings)
    return {
        "pairs": pairs,
        f"{old_name}_median_ms": old_median,
        f"{new_name}_median_ms": new_median,
        "paired_saving_median_ms": paired_saving,
        "paired_improvement_fraction": paired_saving / old_median,
        f"{new_name}_faster_pairs": sum(value > 0.0 for value in savings),
        "samples_ms": samples,
        "paired_savings_ms": savings,
    }


def checker(data, function):
    try:
        output = parent(data, function)
        torch.cuda.synchronize()
        good, message = check_implementation(data, output)
        del output
        return {"passed": bool(good), "message": message, "error": None}
    except Exception as error:
        torch.cuda.synchronize()
        return {"passed": False, "message": "raised", "error": repr(error)}


@torch.no_grad()
def main():
    assert_hash("start")
    device = torch.cuda.current_device()
    if int(torch.cuda.current_stream(device).cuda_stream) != int(
        torch.cuda.default_stream(device).cuda_stream
    ):
        raise RuntimeError("default stream required")
    props = torch.cuda.get_device_properties(device)
    outsiders = foreign_processes(str(props.uuid))
    if outsiders:
        raise RuntimeError(f"foreign processes: {outsiders}")

    actual = matrix_for(DECLARED_SEED)
    projected = capture_projected(actual)
    RISK_LOG.clear()
    stage_safe = paired(
        lambda: safe(projected), lambda: guarded(projected), STAGE_PAIRS
    )
    stage_risk_counts = list(RISK_LOG)
    RISK_LOG.clear()
    stage_current = paired(
        lambda: CURRENT(projected),
        lambda: guarded(projected),
        STAGE_PAIRS,
        labels=("current", "guarded"),
    )

    checks = {
        "actual_safe": checker(actual, safe),
        "actual_current": checker(actual, CURRENT),
        "actual_guarded": checker(actual, guarded),
    }
    risk_by_seed = {"actual": RISK_LOG[-1]}
    for rotation in ROTATIONS:
        declared = _combine(DECLARED_SEED, rotation)
        data = matrix_for(declared)
        before = len(RISK_LOG)
        checks[f"rotation_{rotation}_safe"] = checker(data, safe)
        checks[f"rotation_{rotation}_current"] = checker(data, CURRENT)
        checks[f"rotation_{rotation}_guarded"] = checker(data, guarded)
        risk_by_seed[str(rotation)] = RISK_LOG[before] if len(RISK_LOG) > before else None
        print(
            f"rotation={rotation} risk={risk_by_seed[str(rotation)]} "
            f"guarded={checks[f'rotation_{rotation}_guarded']}",
            flush=True,
        )
        del data

    all_guarded_pass = all(
        row["passed"]
        for name, row in checks.items()
        if name.endswith("guarded")
    )
    stage_gate = stage_safe["paired_saving_median_ms"] >= 0.5
    parent_result = None
    if all_guarded_pass and stage_gate:
        parent_result = paired(
            lambda: parent(actual, safe),
            lambda: parent(actual, guarded),
            PARENT_PAIRS,
        )

    result = {
        "experiment": EXPERIMENT,
        "submission_sha256_before": EXPECTED_HASH,
        "submission_sha256_after": source_hash(),
        "submission_modified": False,
        "device": {
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "logical_index": device,
            "name": props.name,
            "uuid": str(props.uuid),
            "default_stream_verified": True,
        },
        "pivot_ratio_threshold": PIVOT_RATIO_THRESHOLD,
        "stage24_safe_vs_guarded": stage_safe,
        "stage24_current_vs_guarded": stage_current,
        "stage_risk_counts": stage_risk_counts,
        "risk_counts_by_seed": risk_by_seed,
        "checks": checks,
        "all_guarded_checks_pass": all_guarded_pass,
        "safe_saving_gate_0_5ms": stage_gate,
        "parent32_safe_vs_guarded": parent_result,
        "auxiliary_streams": False,
    }
    assert_hash("finish")
    RESULT_PATH.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
