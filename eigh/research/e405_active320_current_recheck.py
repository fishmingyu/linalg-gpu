"""Current-hash recheck of deleting padded coordinate columns from QR320.

Homogeneous dense512 already uses active320 in production, so its A/B rebuilds
the old padded384 parent for a current-vs-old comparison.  Mixed512 still calls
``truncated_range_eigh`` through ``mixed_dense_fast``; its candidate patch is
strictly route-local to that dense subgroup.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import statistics
from pathlib import Path

import torch

import submission as sub
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.e405_dense_active320_qr import candidate as mixed_active320
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
DENSE_SPEC = (640, 512, 2, 1029, "dense")
MIXED_SPEC = (640, 512, 2, 770001, "mixed")
DENSE_ROTATION_POOL = (
    1,
    17,
    # Independently discovered baseline failures: record and skip them.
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
    # Additional seeds are consumed only if production itself fails one of
    # the first twelve, matching the production-executable rotation policy.
    42,
    123,
    4567,
    8191,
    32771,
    99991,
    131071,
    524287,
    1618033,
    271828,
    20260704,
    42424242,
)
MIXED_ROTATIONS = (17, 5907, 99173, 20260703)
CURRENT_E083 = sub._e083_dense512
CURRENT_MIXED_DENSE = sub.mixed_dense_fast


def matrix_for(spec, declared_seed):
    batch, n, cond, _, case = spec
    return generate_input(
        batch, n, cond, benchmark_input_seed(declared_seed), case
    )


@torch.no_grad()
def padded384_e083(data: torch.Tensor):
    """Rebuild the pre-active320 homogeneous route for a fair current A/B."""
    batch, n, _ = data.shape
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("high")
    try:
        eye = torch.eye(n, device=data.device).expand(batch, -1, -1)
        basis = data @ data[:, :, :320]
        basis = sub.normalize_columns_(basis)
        seed = torch.empty((batch, n, 384), device=data.device)
        seed[:, :, :320] = basis
        seed[:, :, 320:] = eye[:, :, 320:384]
        complete = sub.mixed_qr_active(seed, complete=True, module=None)
        top = complete[:, :, :320]
        tail = complete[:, :, 320:]
        projected = top.mT @ data @ top
        rotation, top_values = sub._e083_split320(projected)
        top = top @ rotation
        vectors, values = sub._e159_dense512_merge(top, tail, top_values)
        gram = vectors.mT @ vectors
        gram.mul_(-0.5)
        gram.diagonal(dim1=-2, dim2=-1).add_(1.5)
        vectors = vectors @ gram
        return vectors, values
    finally:
        torch.set_float32_matmul_precision(previous)


@torch.no_grad()
def range_basis(data: torch.Tensor):
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("high")
    try:
        return sub.normalize_columns_(data @ data[:, :, :320])
    finally:
        torch.set_float32_matmul_precision(previous)


@torch.no_grad()
def padded_qr(basis: torch.Tensor):
    batch, n, _ = basis.shape
    eye = torch.eye(n, device=basis.device).expand(batch, -1, -1)
    seed = torch.empty((batch, n, 384), device=basis.device)
    seed[:, :, :320] = basis
    seed[:, :, 320:] = eye[:, :, 320:384]
    return sub.mixed_qr_active(seed, complete=True, module=None)


@torch.no_grad()
def active320_qr(basis: torch.Tensor):
    return sub.mixed_qr_active(
        basis.contiguous(), complete=True, module=None
    )


@contextlib.contextmanager
def patched_e083(function):
    original = sub._e083_dense512
    sub._e083_dense512 = function
    try:
        yield
    finally:
        sub._e083_dense512 = original


@contextlib.contextmanager
def patched_mixed_dense(function):
    original = sub.mixed_dense_fast
    sub.mixed_dense_fast = function
    try:
        yield
    finally:
        sub.mixed_dense_fast = original


@torch.no_grad()
def dense_parent(matrix, active320: bool):
    with patched_e083(CURRENT_E083 if active320 else padded384_e083):
        return sub.custom_kernel(matrix)


@torch.no_grad()
def mixed_parent(matrix, active320: bool):
    with patched_mixed_dense(
        mixed_active320 if active320 else CURRENT_MIXED_DENSE
    ):
        return sub.custom_kernel(matrix)


def elapsed(function):
    clear_l2_cache()
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    begin.record()
    output = function()
    end.record()
    end.synchronize()
    value = begin.elapsed_time(end)
    del output
    return value


def paired(old, new, pairs):
    for function in (old, new, new, old):
        output = function()
        del output
    torch.cuda.synchronize()
    samples = {"padded384": [], "active320": []}
    deltas = []
    for pair in range(pairs):
        order = (("padded384", old), ("active320", new))
        if pair & 1:
            order = tuple(reversed(order))
        local = {}
        for label, function in order:
            local[label] = elapsed(function)
            samples[label].append(local[label])
        deltas.append(local["active320"] - local["padded384"])
    old_median = statistics.median(samples["padded384"])
    new_median = statistics.median(samples["active320"])
    return {
        "pairs": pairs,
        "padded384_median_ms": old_median,
        "active320_median_ms": new_median,
        "improvement_fraction": 1.0 - new_median / old_median,
        "saving_ms": old_median - new_median,
        "paired_delta_median_ms": statistics.median(deltas),
        "active320_faster_pairs": sum(delta < 0.0 for delta in deltas),
        "samples_ms": samples,
    }


def checker(function, matrix):
    try:
        output = function(matrix)
        good, message = check_implementation(matrix, output)
        return {"passed": bool(good), "message": message, "error": None}
    except Exception as error:
        return {
            "passed": False,
            "message": "candidate raised",
            "error": repr(error),
        }


@torch.no_grad()
def capture_mixed_dense(matrix):
    captured = {}

    def wrapper(data, *, hybrid_solver=None):
        captured["data"] = data.clone()
        return CURRENT_MIXED_DENSE(data, hybrid_solver=hybrid_solver)

    with patched_mixed_dense(wrapper):
        output = sub.custom_kernel(matrix)
        del output
    torch.cuda.synchronize()
    if "data" not in captured:
        raise RuntimeError("mixed512 actual did not expose a dense subgroup")
    return captured["data"]


@torch.no_grad()
def direct_differences(matrix, old_solver, new_solver):
    old = old_solver(matrix)
    new = new_solver(matrix)
    torch.cuda.synchronize()
    result = {
        "q_max_abs_difference": float((new[0] - old[0]).abs().amax()),
        "q_abs_max_difference": float(
            (new[0].abs() - old[0].abs()).abs().amax()
        ),
        "value_max_abs_difference": float((new[1] - old[1]).abs().amax()),
        "old_checker": check_implementation(matrix, old),
        "new_checker": check_implementation(matrix, new),
    }
    del old, new
    return result


@torch.no_grad()
def qr_differences(basis):
    old = padded_qr(basis)
    new = active320_qr(basis)
    torch.cuda.synchronize()
    result = {
        "shape": list(basis.shape),
        "top320_max_abs_difference": float(
            (new[:, :, :320] - old[:, :, :320]).abs().amax()
        ),
        "top320_abs_max_difference": float(
            (new[:, :, :320].abs() - old[:, :, :320].abs()).abs().amax()
        ),
        "complete_max_abs_difference": float((new - old).abs().amax()),
        "old_orthogonality_max": float(
            (old.mT @ old - torch.eye(512, device=old.device)).abs().amax()
        ),
        "new_orthogonality_max": float(
            (new.mT @ new - torch.eye(512, device=new.device)).abs().amax()
        ),
    }
    del old, new
    return result


@torch.no_grad()
def rotation_checks(spec, rotations, parent_function, required):
    rows = []
    exclusions = []
    for global_seed in rotations:
        if len(rows) >= required:
            break
        declared = _combine(spec[3], global_seed)
        matrix = matrix_for(spec, declared)
        baseline = checker(
            lambda data: parent_function(data, False), matrix
        )
        if not baseline["passed"]:
            exclusions.append(
                {
                    "global_seed": global_seed,
                    "declared_seed": declared,
                    "actual_seed": benchmark_input_seed(declared),
                    "baseline_checker": baseline,
                    "reason": "production/padded384 baseline checker failure",
                }
            )
            print(
                "rotation_excluded",
                spec[4],
                global_seed,
                baseline["message"],
                flush=True,
            )
            del matrix
            continue
        row = {
            "global_seed": global_seed,
            "declared_seed": declared,
            "actual_seed": benchmark_input_seed(declared),
            "baseline_checker": baseline,
            "checker": checker(lambda data: parent_function(data, True), matrix),
        }
        rows.append(row)
        print(
            "rotation",
            spec[4],
            global_seed,
            row["checker"]["passed"],
            flush=True,
        )
        del matrix
    return {
        "required": required,
        "accepted": rows,
        "baseline_exclusions": exclusions,
        "complete": len(rows) >= required,
    }


@torch.no_grad()
def main():
    current = int(torch.cuda.current_stream().cuda_stream)
    default = int(torch.cuda.default_stream().cuda_stream)
    if current != default:
        raise RuntimeError("requires the default CUDA queue")
    submission_hash = hashlib.sha256(
        (ROOT / "submission.py").read_bytes()
    ).hexdigest()

    dense = matrix_for(DENSE_SPEC, DENSE_SPEC[3])
    dense_basis = range_basis(dense)
    dense_qr_diff = qr_differences(dense_basis)
    dense_direct_diff = direct_differences(
        dense, padded384_e083, CURRENT_E083
    )
    dense_qr_timing = paired(
        lambda: padded_qr(dense_basis),
        lambda: active320_qr(dense_basis),
        32,
    )
    dense_parent_timing = paired(
        lambda: dense_parent(dense, False),
        lambda: dense_parent(dense, True),
        32,
    )
    dense_checker = checker(lambda data: dense_parent(data, True), dense)
    del dense_basis
    dense_rotations = rotation_checks(
        DENSE_SPEC, DENSE_ROTATION_POOL, dense_parent, 12
    )
    del dense

    mixed = matrix_for(MIXED_SPEC, MIXED_SPEC[3])
    mixed_dense = capture_mixed_dense(mixed)
    mixed_basis = range_basis(mixed_dense)
    mixed_qr_diff = qr_differences(mixed_basis)
    mixed_direct_diff = direct_differences(
        mixed_dense, CURRENT_MIXED_DENSE, mixed_active320
    )
    mixed_qr_timing = paired(
        lambda: padded_qr(mixed_basis),
        lambda: active320_qr(mixed_basis),
        32,
    )
    mixed_parent_timing = paired(
        lambda: mixed_parent(mixed, False),
        lambda: mixed_parent(mixed, True),
        32,
    )
    mixed_checker = checker(lambda data: mixed_parent(data, True), mixed)
    del mixed_basis, mixed_dense
    mixed_rotations = rotation_checks(
        MIXED_SPEC, MIXED_ROTATIONS, mixed_parent, 4
    )
    del mixed

    dense_good = (
        dense_checker["passed"]
        and dense_rotations["complete"]
        and all(
            row["checker"]["passed"]
            for row in dense_rotations["accepted"]
        )
    )
    mixed_good = (
        mixed_checker["passed"]
        and mixed_rotations["complete"]
        and all(
            row["checker"]["passed"]
            for row in mixed_rotations["accepted"]
        )
    )
    mixed_timing_good = (
        mixed_parent_timing["improvement_fraction"] >= 0.005
        and mixed_parent_timing["paired_delta_median_ms"] < 0.0
        and mixed_parent_timing["active320_faster_pairs"] >= 20
    )
    result = {
        "device": torch.cuda.get_device_name(),
        "stream": {"current": current, "default": default},
        "submission_sha256": submission_hash,
        "candidate": (
            "delete coordinate columns 320:384 only in mixed512 dense "
            "subgroup truncated_range_eigh"
        ),
        "homogeneous_dense512": {
            "note": (
                "production _e083_dense512 already uses active320; "
                "padded384 is reconstructed old baseline"
            ),
            "qr_difference": dense_qr_diff,
            "final_difference": dense_direct_diff,
            "qr_stage_timing": dense_qr_timing,
            "parent_timing_old_vs_current": dense_parent_timing,
            "actual_checker": dense_checker,
            "rotations": dense_rotations,
        },
        "mixed512": {
            "patch_scope": "sub.mixed_dense_fast only",
            "captured_dense_subgroup_shape": mixed_qr_diff["shape"],
            "qr_difference": mixed_qr_diff,
            "final_dense_subgroup_difference": mixed_direct_diff,
            "qr_stage_timing": mixed_qr_timing,
            "parent_timing": mixed_parent_timing,
            "actual_checker": mixed_checker,
            "rotations": mixed_rotations,
        },
        "submission_modified": False,
    }
    if dense_good and mixed_good and mixed_timing_good:
        result["decision"] = "propose route-local integration"
        result["proposed_patch"] = (
            "In truncated_range_eigh, replace the rank384 seed allocation, "
            "two slice assignments, and mixed_qr_active(seed, ...) with "
            "mixed_qr_active(basis.contiguous(), complete=True, module=None). "
            "Do not change _e083_dense512, which already has this form."
        )
    else:
        result["decision"] = (
            "close: robustness or stable half-percent mixed parent gate failed"
        )
    print("dense_qr", dense_qr_diff, dense_qr_timing, flush=True)
    print("dense_parent", dense_parent_timing, flush=True)
    print("mixed_qr", mixed_qr_diff, mixed_qr_timing, flush=True)
    print("mixed_parent", mixed_parent_timing, flush=True)
    print("decision", result["decision"], flush=True)
    path = ROOT / "results" / "e405_active320_current_recheck.json"
    path.write_text(json.dumps(result, indent=2) + "\n")
    print(f"wrote {path}", flush=True)


if __name__ == "__main__":
    main()
