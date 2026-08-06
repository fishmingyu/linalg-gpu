"""Route-local mixed512 pooled n320 solver: direct owned -> E083 split320."""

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


EXPECTED_HASH = "0517c9ba33252b7d3168caa327523dfbd351e91c1a4590362ac2bab493a7deb5"
GPU3_UUID = "d48750bd-4fd9-e0cc-f722-20f4efab25bf"
OUTPUT = ROOT / "results/e707_mixed512_pool_split320.json"
LOG = ROOT / "results/e707_mixed512_pool_split320.log"
ROTATIONS = (17, 5907, 99173, 20260703)
ORIGINAL_LEAF = sub.owned_eigh_n320
ORIGINAL_SPLIT = sub._e083_split320
ORIGINAL_SPLIT_IMPL = sub._e083_split320_impl
_SAFE_MASKS: list[torch.Tensor] = []


def source_hash():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def watchdog(stage):
    observed = source_hash()
    if observed != EXPECTED_HASH:
        raise RuntimeError(f"hash drift at {stage}: {observed}")


def environment():
    watchdog("environment")
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    uuid = str(props.uuid)
    if uuid != GPU3_UUID:
        raise RuntimeError(f"wrong GPU3 UUID: {uuid}")
    current = int(torch.cuda.current_stream().cuda_stream)
    default = int(torch.cuda.default_stream().cuda_stream)
    if current != default:
        raise RuntimeError("default stream required")
    text = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid,gpu_uuid,used_memory",
         "--format=csv,noheader,nounits"], text=True
    )
    foreign = []
    for line in text.splitlines():
        fields = [part.strip() for part in line.split(",")]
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


def _record_safe(mask):
    _SAFE_MASKS.append(mask.detach().clone())


def build_capture_impl():
    source = inspect.getsource(ORIGINAL_SPLIT_IMPL)
    if source.count("_e083_split320_impl") != 2:
        raise RuntimeError("split320 recursive symbol count changed")
    source = source.replace("_e083_split320_impl", "_e707_split320_impl")
    old = '''        failed = ~finite
        if bool(failed.any().item()):
'''
    new = '''        failed = ~finite
        _e707_record_safe_mask(failed)
        if bool(failed.any().item()):
'''
    if source.count(old) != 1:
        raise RuntimeError("split320 safe-mask anchor changed")
    source = source.replace(old, new, 1)
    namespace = dict(sub.__dict__)
    namespace["_e707_record_safe_mask"] = _record_safe
    exec(source, namespace)
    return namespace["_e707_split320_impl"]


CAPTURE_SPLIT_IMPL = build_capture_impl()


def finite_mask(vectors, values):
    return torch.isfinite(vectors).all(dim=(-2, -1)) & torch.isfinite(
        values
    ).all(dim=-1)


@torch.no_grad()
def candidate_leaf(matrix):
    vectors, values = ORIGINAL_SPLIT(matrix)
    exact = ~finite_mask(vectors, values)
    if bool(exact.any().item()):
        exact_values, exact_vectors = torch.linalg.eigh(
            matrix[exact].contiguous()
        )
        vectors = vectors.clone()
        values = values.clone()
        vectors[exact] = exact_vectors
        values[exact] = exact_values
    return vectors, values


@torch.no_grad()
def captured_candidate_leaf(matrix):
    _SAFE_MASKS.clear()
    vectors, values = CAPTURE_SPLIT_IMPL(
        matrix, skip_first_checkpoint=True
    )
    if len(_SAFE_MASKS) != 1:
        raise RuntimeError(f"safe mask capture count: {len(_SAFE_MASKS)}")
    safe_rerun = _SAFE_MASKS[0]
    exact = ~finite_mask(vectors, values)
    if bool(exact.any().item()):
        exact_values, exact_vectors = torch.linalg.eigh(
            matrix[exact].contiguous()
        )
        vectors = vectors.clone()
        values = values.clone()
        vectors[exact] = exact_vectors
        values[exact] = exact_values
    captured_candidate_leaf.last_masks = (
        safe_rerun.detach().clone(), exact.detach().clone()
    )
    return vectors, values


@contextlib.contextmanager
def patched(mode):
    leaf = (
        ORIGINAL_LEAF if mode == "production"
        else captured_candidate_leaf if mode == "capture"
        else candidate_leaf
    )
    sub.owned_eigh_n320 = leaf
    try:
        yield
    finally:
        sub.owned_eigh_n320 = ORIGINAL_LEAF


def matrix_for(rotation=None):
    declared = 770001 if rotation is None else _combine(770001, rotation)
    return generate_input(
        640, 512, 2, benchmark_input_seed(declared), "mixed"
    ), declared


@torch.no_grad()
def parent(matrix, mode):
    with patched(mode):
        return sub.custom_kernel(matrix)


@torch.no_grad()
def stage(projected, mode):
    if mode == "production":
        return ORIGINAL_LEAF(projected)
    if mode == "capture":
        return captured_candidate_leaf(projected)
    return candidate_leaf(projected)


@torch.no_grad()
def capture_projected(matrix):
    captured = []

    def capture(projected):
        captured.append(projected.detach().clone())
        return ORIGINAL_LEAF(projected)

    sub.owned_eigh_n320 = capture
    try:
        output = sub.custom_kernel(matrix)
        torch.cuda.synchronize()
    finally:
        sub.owned_eigh_n320 = ORIGINAL_LEAF
    if len(captured) != 1:
        raise RuntimeError(f"projected capture count: {len(captured)}")
    return output, captured[0]


def checked(matrix, output):
    checker = check_implementation(matrix, output)
    finite = bool(
        torch.isfinite(output[0]).all().item()
        and torch.isfinite(output[1]).all().item()
    )
    return {"checker": checker, "all_finite": finite,
            "passed": bool(checker[0] and finite)}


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


def paired(old, new, pairs, label, lines):
    for function in (old, new, new, old):
        output = function(); del output
    torch.cuda.synchronize()
    old_samples, new_samples, savings = [], [], []
    for index in range(pairs):
        order = (("old", old), ("new", new))
        if index % 2:
            order = tuple(reversed(order))
        row = {}
        for name, function in order:
            row[name] = elapsed(function)
        old_samples.append(row["old"])
        new_samples.append(row["new"])
        savings.append(row["old"] - row["new"])
        line = (
            f"{label} pair={index + 1:02d}/{pairs} old={row['old']:.6f} "
            f"new={row['new']:.6f} saving={savings[-1]:+.6f}"
        )
        print(line, flush=True); lines.append(line)
        watchdog(f"{label}_{index + 1}")
    return {
        "pairs": pairs,
        "production_median_ms": statistics.median(old_samples),
        "candidate_median_ms": statistics.median(new_samples),
        "paired_saving_median_ms": statistics.median(savings),
        "candidate_faster_pairs": sum(value > 0 for value in savings),
        "production_samples_ms": old_samples,
        "candidate_samples_ms": new_samples,
        "paired_savings_ms": savings,
    }


def mask_indices(mask):
    return [int(x) for x in torch.nonzero(mask)[:, 0].cpu().tolist()]


@torch.no_grad()
def main():
    watchdog("start")
    before = environment()
    lines = [
        f"transition=3404b42f_to_{EXPECTED_HASH}",
        f"start_hash={source_hash()}",
    ]
    actual, _ = matrix_for()
    production_output, projected = capture_projected(actual)
    production_check = checked(actual, production_output)
    del production_output
    if projected.shape[0] != 331:
        raise RuntimeError(f"unexpected pooled projected shape: {projected.shape}")

    rows = []
    strict = production_check["passed"]
    for rotation in (None, *ROTATIONS):
        matrix, declared = (
            (actual, 770001) if rotation is None else matrix_for(rotation)
        )
        output = parent(matrix, "capture")
        result = checked(matrix, output)
        safe_mask, exact_mask = captured_candidate_leaf.last_masks
        row = {
            "rotation": rotation,
            "declared_seed": declared,
            "candidate": result,
            "pooled_projected_rows": int(safe_mask.numel()),
            "safe_rerun_indices": mask_indices(safe_mask),
            "full_exact_indices": mask_indices(exact_mask),
        }
        row["passed"] = result["passed"]
        strict &= row["passed"]
        rows.append(row)
        line = (
            f"rotation={rotation} strict={result['passed']} "
            f"pooled={safe_mask.numel()} safe={mask_indices(safe_mask)} "
            f"exact={mask_indices(exact_mask)}"
        )
        print(line, flush=True); lines.append(line)
        watchdog(f"screen_{rotation}")
        del output
        if rotation is not None:
            del matrix

    stage_check = None
    stage_timing = None
    parent_timing = None
    if strict:
        stage_output = stage(projected, "candidate")
        stage_check = checked(projected, stage_output)
        del stage_output
        # The pool includes PSD projections whose standalone normalization is
        # not the public n512 checker domain.  Record this diagnostic, but the
        # authoritative gate is the retained full-parent checker plus both
        # finite-recovery masks on actual and rotations.
    if strict:
        stage_timing = paired(
            lambda: stage(projected, "production"),
            lambda: stage(projected, "candidate"),
            24, "stage", lines,
        )
        parent_timing = paired(
            lambda: parent(actual, "production"),
            lambda: parent(actual, "candidate"),
            32, "parent", lines,
        )
    gate = bool(
        strict and parent_timing["paired_saving_median_ms"] >= 0.5
        and parent_timing["candidate_faster_pairs"] >= 24
    )
    decision = "PROMOTE" if gate else (
        "NO_GO_SCREEN" if not strict else "NO_GO_PARENT"
    )
    watchdog("finish")
    after = environment()
    result = {
        "experiment": "E707 mixed512 dense/PSD pooled n320 E083 split solver",
        "submission_hash_transition": {
            "previous": "3404b42f3de90ce2ce672d66647e1fac8c788a4ce9d619b5e3f472982bc3a768",
            "current": EXPECTED_HASH,
            "reason": "E690 dense2048 route-only Newton combo",
            "overlap": False,
        },
        "submission_sha256_before": EXPECTED_HASH,
        "submission_sha256_after": source_hash(),
        "submission_modified": False,
        "environment_before": before,
        "environment_after": after,
        "scope": (
            "patch owned_eigh_n320 only while mixed_dense_fast calls "
            "truncated_range_eigh(projected_solver='owned320'); homogeneous "
            "_e083_dense512 remains unchanged"
        ),
        "production_actual": production_check,
        "projected_shape": list(projected.shape),
        "checks": rows,
        "strict_actual_and_four_rotations": strict,
        "stage_check": stage_check,
        "stage24": stage_timing,
        "parent32": parent_timing,
        "gate": {"required_saving_ms": 0.5, "required_wins": 24,
                 "required_pairs": 32, "passed": gate},
        "decision": decision,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    lines.append(f"decision={decision} strict={strict} gate={gate}")
    LOG.write_text("\n".join(lines) + "\n")
    print("FINAL_RESULT", json.dumps({
        "decision": decision, "strict": strict,
        "stage": stage_timing, "parent": parent_timing,
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
