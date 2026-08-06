"""Wide production audit for integrated repeated1024 pivoted whitening.

This does not install a candidate.  A route-local recording wrapper forwards
to the exact production repeated solver, while an eigh wrapper records any
full-n1024 fallback rows before forwarding to the exact production eigh.
"""

from __future__ import annotations

import hashlib
import inspect
import json
from pathlib import Path
import re
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import submission as sub
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed


EXPECTED_HASH = "ef84b742ea4eeb5f1c5ac82eb1f4165b74205361e249f04d9845d36b0a480cda"
EXPECTED_GPU_UUID = "1a3926c2-7fb0-74c6-559b-f515e8514813"
DECLARED_SEED = 770002
ROTATIONS = (
    1, 2, 3, 5, 7, 11, 13, 17, 31, 41, 42, 97,
    127, 257, 313, 509, 1021, 2027, 4093, 5907, 7919, 8191,
    16381, 32749, 32771, 65535, 65536, 65537, 99173, 99991,
    104729, 131071, 262147, 314159, 524287, 999983, 1234567,
    1618033, 7654321, 8675309,
)
OUTPUT = ROOT / "results/e745_repeated1024_production_wide_audit.json"
ORIGINAL_REPEATED = sub.mixed_repeated_krylov_eigh
ORIGINAL_EIGH = torch.linalg.eigh
METRICS = (
    "scaled_eigen_residual",
    "scaled_reconstruction_residual",
    "scaled_diagonalization_residual",
    "scaled_orthogonality_residual",
)


def source_hash() -> str:
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def watchdog(stage: str) -> None:
    observed = source_hash()
    if observed != EXPECTED_HASH:
        raise RuntimeError(f"source drift at {stage}: {observed}")


def environment() -> dict:
    device = torch.cuda.current_device()
    properties = torch.cuda.get_device_properties(device)
    current = int(torch.cuda.current_stream(device).cuda_stream)
    default = int(torch.cuda.default_stream(device).cuda_stream)
    if str(properties.uuid) != EXPECTED_GPU_UUID:
        raise RuntimeError(f"wrong physical GPU: {properties.uuid}")
    if current != default:
        raise RuntimeError("default CUDA stream required")
    return {
        "logical_index": device,
        "name": properties.name,
        "uuid": str(properties.uuid),
        "current_stream": current,
        "default_stream": default,
    }


def matrix_for(rotation: int) -> tuple[torch.Tensor, int]:
    declared = _combine(DECLARED_SEED, rotation)
    matrix = generate_input(
        60, 1024, 2, benchmark_input_seed(declared), "mixed"
    )
    return matrix, declared


def row_keys(matrix: torch.Tensor) -> list[tuple[float, float, float]]:
    keys = torch.stack(
        (matrix[:, 0, 0], matrix[:, 1, 1], matrix[:, 0, 1]), dim=1
    )
    return [tuple(float(value) for value in row) for row in keys.cpu().tolist()]


def indices(mask: torch.Tensor) -> list[int]:
    return [int(value) for value in torch.nonzero(mask)[:, 0].cpu().tolist()]


def metrics(message: str) -> dict:
    parsed = {}
    for name in METRICS:
        match = re.search(rf"{name}=([0-9.eE+-]+)", message)
        parsed[name] = float(match.group(1)) if match else None
    return parsed


def checked(matrix: torch.Tensor, output) -> dict:
    checker = check_implementation(matrix, output)
    finite = bool(
        torch.isfinite(output[0]).all().item()
        and torch.isfinite(output[1]).all().item()
    )
    return {
        "checker": checker,
        "finite": finite,
        "metrics": metrics(checker[1]),
        "passed": bool(checker[0] and finite),
    }


def static_audit() -> dict:
    repeated_source = inspect.getsource(sub.mixed_repeated_krylov_eigh)
    partition_source = inspect.getsource(sub._mixed_1024_repeated_partitioned)
    checks = {
        "fixed_112_to_64_route": (
            "n == 1024 and seed_width == 112" in repeated_source
            and "_repeated_pivot112_rank64_whiten" in repeated_source
        ),
        "sylvester_enabled_for_1024": (
            "or (n == 1024 and seed_width == 112)" in repeated_source
        ),
        "outer_repeated_newton_removed": (
            "identity = torch.eye(1024" not in partition_source
        ),
        "n512_pivot_route_retained": (
            "n == 512 and seed_width == 40" in repeated_source
            and "_repeated_pivot40_rank32_whiten" in repeated_source
        ),
    }
    return {"checks": checks, "passed": all(checks.values())}


def minimum_patch_description() -> dict:
    return {
        "scope": [
            "add fixed 112x112 -> rank64 pivoted-Cholesky CUDA assets",
            "dispatch only n1024/seed_width112 whitening to the new assets",
            "reuse the existing cross-group Sylvester plus Newton correction",
            "remove the now-redundant outer repeated-only Newton step",
        ],
        "unchanged": [
            "n512/seed_width40 pivoted-Cholesky route",
            "mixed1024 routing thresholds and non-repeated solvers",
            "all fallback exception handlers",
        ],
    }


@torch.no_grad()
def audit_case(rotation: int, ordinal: int) -> dict:
    watchdog(f"before_rotation_{rotation}")
    matrix, declared = matrix_for(rotation)
    base_keys = row_keys(matrix)
    if len(set(base_keys)) != len(base_keys):
        raise RuntimeError("row-key collision prevents fallback audit")
    index_by_key = {key: index for index, key in enumerate(base_keys)}

    route_flags, repeated_profile, fast_geometric, stats = (
        sub._e094_fused_n1024_route(matrix)
    )
    expected_indices = indices(repeated_profile)
    trace = stats[:, 0]
    frobenius_squared = stats[:, 1].clamp_min(1.0e-30)
    dynamic = stats[:, 3] / stats[:, 2].clamp_min(1.0e-30)
    ratio = trace / frobenius_squared.sqrt()
    dense = (
        (dynamic > 1.0e3)
        & (dynamic < 1.0e6)
        & (ratio.abs() < 0.5)
    )
    clustered = (dynamic < 1.01) & (ratio > 1.0) & ~repeated_profile
    partition_masks = {
        "dense": dense,
        "repeated": repeated_profile & ~(dense | clustered),
        "clustered": clustered,
        "exact": ~(dense | repeated_profile | clustered),
    }
    partition_indices = {
        name: indices(mask) for name, mask in partition_masks.items()
    }
    captured_inputs = []
    captured_outputs = []
    fallback_keys = []

    def repeated_wrapper(data: torch.Tensor, *, seed_width: int = 40):
        output = ORIGINAL_REPEATED(data, seed_width=seed_width)
        if data.shape[-1] == 1024 and seed_width == 112:
            captured_inputs.append(data.detach().clone())
            captured_outputs.append(output)
        return output

    def eigh_wrapper(data: torch.Tensor, *args, **kwargs):
        if data.ndim == 3 and data.shape[-2:] == (1024, 1024):
            fallback_keys.extend(row_keys(data))
        return ORIGINAL_EIGH(data, *args, **kwargs)

    sub.mixed_repeated_krylov_eigh = repeated_wrapper
    torch.linalg.eigh = eigh_wrapper
    error = None
    output = None
    try:
        output = sub.custom_kernel(matrix)
        torch.cuda.synchronize()
    except Exception as exception:  # recorded as first-failure evidence
        torch.cuda.synchronize()
        error = repr(exception)
    finally:
        sub.mixed_repeated_krylov_eigh = ORIGINAL_REPEATED
        torch.linalg.eigh = ORIGINAL_EIGH

    if any(key not in index_by_key for key in fallback_keys):
        raise RuntimeError("unmapped full-n1024 fallback row")
    fallback_indices = sorted(
        {index_by_key[key] for key in fallback_keys}
    )
    captured_keys = [
        key for local in captured_inputs for key in row_keys(local)
    ]
    if any(key not in index_by_key for key in captured_keys):
        raise RuntimeError("unmapped repeated capture row")
    captured_indices = sorted(index_by_key[key] for key in captured_keys)

    parent_check = (
        checked(matrix, output)
        if output is not None
        else {
            "checker": [False, "production parent raised"],
            "finite": False,
            "metrics": {name: None for name in METRICS},
            "passed": False,
        }
    )
    stage_checks = [
        checked(local, local_output)
        for local, local_output in zip(captured_inputs, captured_outputs)
    ]
    route_ok = bool(
        (route_flags & 16)
        and captured_indices == expected_indices
        and len(captured_inputs) == (1 if expected_indices else 0)
    )
    fallback_repeated_intersection = sorted(
        set(fallback_indices).intersection(expected_indices)
    )
    safe = bool(
        error is None
        and parent_check["passed"]
        and all(record["passed"] for record in stage_checks)
        and route_ok
        and not fallback_repeated_intersection
    )
    fallback_partition = {
        name: sorted(set(fallback_indices).intersection(local_indices))
        for name, local_indices in partition_indices.items()
    }
    row = {
        "ordinal": ordinal,
        "rotation": rotation,
        "declared_seed": declared,
        "effective_seed": benchmark_input_seed(declared),
        "route_flags": route_flags,
        "fast_geometric": fast_geometric,
        "repeated_profile_count": len(expected_indices),
        "repeated_profile_indices": expected_indices,
        "captured_call_count": len(captured_inputs),
        "captured_repeated_count": len(captured_indices),
        "captured_repeated_indices": captured_indices,
        "route_ok": route_ok,
        "partition_counts": {
            name: len(local_indices)
            for name, local_indices in partition_indices.items()
        },
        "fallback_indices": fallback_indices,
        "fallback_partition": fallback_partition,
        "fallback_repeated_intersection": fallback_repeated_intersection,
        "stage_checks": stage_checks,
        "parent": parent_check,
        "error": error,
        "safe": safe,
    }
    del captured_inputs, captured_outputs
    if output is not None:
        del output
    del matrix
    watchdog(f"after_rotation_{rotation}")
    return row


def write_result(result: dict) -> None:
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")


@torch.no_grad()
def main() -> None:
    watchdog("startup")
    if len(ROTATIONS) < 32 or len(set(ROTATIONS)) != len(ROTATIONS):
        raise RuntimeError("need at least 32 unique deterministic rotations")
    static = static_audit()
    result = {
        "experiment": "E745 integrated repeated1024 production wide audit",
        "submission_sha256": EXPECTED_HASH,
        "environment": environment(),
        "rotation_count_requested": len(ROTATIONS),
        "rotations": list(ROTATIONS),
        "static_audit": static,
        "minimum_patch": minimum_patch_description(),
        "checks": [],
        "decision": "RUNNING",
    }
    if not static["passed"]:
        result["decision"] = "FAIL_STATIC_AUDIT"
        write_result(result)
        return
    write_result(result)

    for ordinal, rotation in enumerate(ROTATIONS):
        row = audit_case(rotation, ordinal)
        result["checks"].append(row)
        stage_ok = all(record["passed"] for record in row["stage_checks"])
        print(
            f"{ordinal + 1:02d}/{len(ROTATIONS):02d} rotation={rotation} "
            f"repeated={row['repeated_profile_count']} "
            f"stage={stage_ok} parent={row['parent']['passed']} "
            f"route={row['route_ok']} fallback={row['fallback_indices']} "
            f"safe={row['safe']}",
            flush=True,
        )
        if not row["safe"]:
            result["decision"] = "FAIL_FIRST_DRIFT"
            result["first_failure"] = row
            result["submission_sha256_at_finish"] = source_hash()
            write_result(result)
            return
        if ordinal % 4 == 3:
            write_result(result)

    result["summary"] = {
        "rotations_completed": len(result["checks"]),
        "all_repeated_subgroups_strict_finite": all(
            all(stage["passed"] for stage in row["stage_checks"])
            for row in result["checks"]
        ),
        "all_full_parents_strict_finite": all(
            row["parent"]["passed"] for row in result["checks"]
        ),
        "all_routes_exact": all(row["route_ok"] for row in result["checks"]),
        "all_full_n1024_fallback_masks_empty": all(
            not row["fallback_indices"] for row in result["checks"]
        ),
        "repeated_count_min": min(
            row["repeated_profile_count"] for row in result["checks"]
        ),
        "repeated_count_max": max(
            row["repeated_profile_count"] for row in result["checks"]
        ),
        "repeated_rows_total": sum(
            row["repeated_profile_count"] for row in result["checks"]
        ),
        "worst_stage_metrics": {
            name: max(
                stage["metrics"][name]
                for row in result["checks"]
                for stage in row["stage_checks"]
            )
            for name in METRICS
        },
        "worst_parent_metrics": {
            name: max(row["parent"]["metrics"][name] for row in result["checks"])
            for name in METRICS
        },
    }
    result["decision"] = "PASS"
    result["submission_sha256_at_finish"] = source_hash()
    write_result(result)
    print(json.dumps({
        "decision": result["decision"],
        "summary": result["summary"],
        "submission_sha256_at_finish": result["submission_sha256_at_finish"],
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
