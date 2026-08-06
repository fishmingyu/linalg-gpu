"""Audit the shared repeated Krylov workspace on official mixed1024."""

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

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import submission as sub
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


EXPECTED_HASH = "4dc2a908b7d55e96a233c72fc714db4acdf4db8cbe240698d4860319f691cae7"
GPU3_UUID = "d48750bd-4fd9-e0cc-f722-20f4efab25bf"
OUTPUT = ROOT / "results/e695_mixed1024_repeated_workspace_audit.json"
LOG = ROOT / "results/e695_mixed1024_repeated_workspace_audit.log"
ROTATIONS = (17, 5907, 99173, 20260703)
CURRENT = sub.mixed_repeated_krylov_eigh


def source_hash():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def watchdog(stage):
    observed = source_hash()
    if observed != EXPECTED_HASH:
        raise RuntimeError(f"hash drift at {stage}: {observed}")


def environment():
    watchdog("environment")
    device = torch.cuda.current_device()
    props = torch.cuda.get_device_properties(device)
    uuid = str(props.uuid)
    if uuid != GPU3_UUID:
        raise RuntimeError(f"wrong GPU3 UUID: {uuid}")
    current = int(torch.cuda.current_stream(device).cuda_stream)
    default = int(torch.cuda.default_stream(device).cuda_stream)
    if current != default:
        raise RuntimeError("default stream required")
    text = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid,gpu_uuid,used_memory",
         "--format=csv,noheader,nounits"], text=True
    )
    foreign = []
    for line in text.splitlines():
        fields = [item.strip() for item in line.split(",")]
        if (len(fields) >= 3
                and fields[1].removeprefix("GPU-") == uuid
                and int(fields[0]) != os.getpid()):
            foreign.append(fields)
    if foreign:
        raise RuntimeError(f"foreign GPU3 processes: {foreign}")
    return {
        "name": props.name,
        "uuid": uuid,
        "current_stream": current,
        "default_stream": default,
        "foreign_processes": foreign,
    }


def build_list_stack_baseline():
    source = inspect.getsource(CURRENT).replace(
        "def mixed_repeated_krylov_eigh(",
        "def _e695_list_stack_repeated_krylov_eigh(",
        1,
    )
    begin = source.index("    groups, width = 16, n // 16\n")
    end = source.index("    gram_values, gram_vectors =", begin)
    old_frontend = '''    groups, width = 16, n // 16
    nodes = torch.linspace(-1.0, 1.0, groups, device=data.device)
    columns = [torch.ones_like(nodes), nodes]
    for _ in range(2, groups):
        columns.append(2.0 * nodes * columns[-1] - columns[-2])
    coefficients = torch.linalg.inv(torch.stack(columns, dim=1).double()).float()
    seed = _mixed_walsh_probes(n, seed_width, data.device).expand(batch, -1, -1)
    powers = [seed, data @ seed]
    for _ in range(2, groups):
        powers.append(2.0 * (data @ powers[-1]) - powers[-2])
    spaces = torch.stack(powers, dim=-1) @ coefficients
    spaces = spaces.permute(0, 3, 1, 2).reshape(
        batch * groups, n, seed_width
    )
'''
    source = source[:begin] + old_frontend + source[end:]
    namespace = dict(sub.__dict__)
    exec(source, namespace)
    return namespace["_e695_list_stack_repeated_krylov_eigh"]


BASELINE = build_list_stack_baseline()


@contextlib.contextmanager
def patched(current: bool):
    sub.mixed_repeated_krylov_eigh = CURRENT if current else BASELINE
    try:
        yield
    finally:
        sub.mixed_repeated_krylov_eigh = CURRENT


def matrix_for(rotation=None):
    declared = 770002 if rotation is None else _combine(770002, rotation)
    return generate_input(
        60, 1024, 2, benchmark_input_seed(declared), "mixed"
    ), declared


def partition_masks(data):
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


@torch.no_grad()
def repeated_stage(matrix, current):
    solver = CURRENT if current else BASELINE
    q, values = solver(matrix, seed_width=112)
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    try:
        identity = torch.eye(1024, device=matrix.device).expand(
            matrix.shape[0], -1, -1
        )
        q = 0.5 * q @ (3.0 * identity - q.mT @ q)
    finally:
        torch.set_float32_matmul_precision(previous)
    return q, values


@torch.no_grad()
def parent(matrix, current):
    with patched(current):
        return sub.custom_kernel(matrix)


def check(function, matrix):
    try:
        output = function()
        torch.cuda.synchronize()
        checker = check_implementation(matrix, output)
        finite = bool(
            torch.isfinite(output[0]).all().item()
            and torch.isfinite(output[1]).all().item()
        )
        del output
        return {"checker": checker, "all_finite": finite,
                "passed": bool(checker[0] and finite)}
    except Exception as error:
        torch.cuda.synchronize()
        return {"checker": [False, repr(error)], "all_finite": False,
                "passed": False}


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


def paired(baseline, current, pairs, label, lines):
    for function in (baseline, current, current, baseline):
        output = function()
        del output
    torch.cuda.synchronize()
    samples = {"baseline": [], "current": []}
    savings = []
    for index in range(pairs):
        order = (
            (("baseline", baseline), ("current", current))
            if index % 2 == 0
            else (("current", current), ("baseline", baseline))
        )
        row = {}
        for name, function in order:
            row[name] = elapsed(function)
            samples[name].append(row[name])
        saving = row["baseline"] - row["current"]
        savings.append(saving)
        line = (
            f"{label} pair={index + 1:02d}/{pairs} "
            f"baseline={row['baseline']:.6f} current={row['current']:.6f} "
            f"saving={saving:+.6f}"
        )
        print(line, flush=True)
        lines.append(line)
        watchdog(f"{label}_{index + 1}")
    baseline_median = statistics.median(samples["baseline"])
    current_median = statistics.median(samples["current"])
    return {
        "pairs": pairs,
        "baseline_median_ms": baseline_median,
        "current_median_ms": current_median,
        "independent_saving_ms": baseline_median - current_median,
        "paired_saving_median_ms": statistics.median(savings),
        "current_faster_pairs": sum(value > 0 for value in savings),
        "baseline_samples_ms": samples["baseline"],
        "current_samples_ms": samples["current"],
        "paired_savings_ms": savings,
    }


@torch.no_grad()
def main():
    watchdog("start")
    before = environment()
    lines = [f"start_hash={source_hash()}"]
    actual, actual_declared = matrix_for()
    masks = partition_masks(actual)
    counts = [int(mask.sum().item()) for mask in masks]
    repeated = actual[masks[1]].contiguous()
    if counts != [17, 8, 4, 31]:
        raise RuntimeError(f"unexpected actual partition: {counts}")

    checks = []
    for rotation in (None, *ROTATIONS):
        matrix, declared = (
            (actual, actual_declared) if rotation is None else matrix_for(rotation)
        )
        local_masks = partition_masks(matrix)
        local = matrix[local_masks[1]].contiguous()
        row = {
            "rotation": rotation,
            "declared_seed": declared,
            "partition_counts": [int(mask.sum().item()) for mask in local_masks],
            "stage_baseline": check(
                lambda local=local: repeated_stage(local, False), local
            ),
            "stage_current": check(
                lambda local=local: repeated_stage(local, True), local
            ),
            "parent_baseline": check(
                lambda matrix=matrix: parent(matrix, False), matrix
            ),
            "parent_current": check(
                lambda matrix=matrix: parent(matrix, True), matrix
            ),
        }
        row["passed"] = all(
            row[name]["passed"] for name in (
                "stage_baseline", "stage_current",
                "parent_baseline", "parent_current",
            )
        )
        checks.append(row)
        line = (
            f"rotation={rotation} counts={row['partition_counts']} "
            f"baseline_stage={row['stage_baseline']['passed']} "
            f"current_stage={row['stage_current']['passed']} "
            f"baseline_parent={row['parent_baseline']['passed']} "
            f"current_parent={row['parent_current']['passed']}"
        )
        print(line, flush=True)
        lines.append(line)
        watchdog(f"check_{rotation}")
        if rotation is not None:
            del matrix, local

    strict = all(row["passed"] for row in checks)
    stage_timing = None
    parent_timing = None
    if strict:
        stage_timing = paired(
            lambda: repeated_stage(repeated, False),
            lambda: repeated_stage(repeated, True),
            24, "stage", lines,
        )
        parent_timing = paired(
            lambda: parent(actual, False),
            lambda: parent(actual, True),
            24, "parent", lines,
        )

    gate = bool(
        parent_timing is not None
        and parent_timing["paired_saving_median_ms"] >= 0.30
        and parent_timing["current_faster_pairs"] >= 18
    )
    decision = (
        "CONFIRM_SHARED_PROMOTION" if strict and gate
        else "ADD_N512_GATE" if strict
        else "REJECT_STRICT"
    )
    watchdog("finish")
    after = environment()
    result = {
        "experiment": "E695 mixed1024 repeated workspace audit",
        "submission_sha256_before": EXPECTED_HASH,
        "submission_sha256_after": source_hash(),
        "submission_modified": False,
        "environment_before": before,
        "environment_after": after,
        "actual_partition_counts": {
            "dense": counts[0], "repeated": counts[1],
            "clustered": counts[2], "exact": counts[3],
        },
        "actual_workspace_bytes": repeated.shape[0] * 16 * 1024 * 112 * 4,
        "actual_workspace_mib": repeated.shape[0] * 16 * 1024 * 112 * 4 / 1024**2,
        "checks": checks,
        "strict_actual_and_four_rotations": strict,
        "stage_timing": stage_timing,
        "parent_timing": parent_timing,
        "gate": {"required_saving_ms": 0.30, "required_wins": 18,
                 "required_pairs": 24, "passed": gate},
        "recommendation": decision,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    lines.append(f"recommendation={decision} strict={strict} gate={gate}")
    LOG.write_text("\n".join(lines) + "\n")
    print("FINAL_RESULT", json.dumps({
        "recommendation": decision,
        "strict": strict,
        "stage": stage_timing,
        "parent": parent_timing,
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
