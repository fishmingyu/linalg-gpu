"""BW473 safe-domain follow-up: radius 1.1 with six sign iterations."""

from __future__ import annotations

import json
from pathlib import Path
import statistics
import sys
import time

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import eval as evaluator
import research.bw473_dense512_split320_sign6_radius as base
import submission as sub
from reference import check_implementation
from research.benchmark_inputs import benchmark_input_seed


EXPECTED_HASH = base.EXPECTED_HASH
RADIUS = 1.1
RESULT_PATH = ROOT / "results/bw473_dense512_split320_sign6_radius11.json"
CANDIDATE = base.compile_variant(RADIUS)


def write_result(result):
    RESULT_PATH.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")


@torch.no_grad()
def domain_record(projected):
    batch = projected.shape[0]
    trace_center = projected.diagonal(dim1=-2, dim2=-1).mean(dim=-1)
    lanczos_median, lower, upper = sub._e188_fused_n320_lanczos3(projected)
    scale = torch.maximum(lower.abs(), upper.abs()).clamp_min(1.0e-20)
    center = torch.where(
        (lower >= -1.0e-2 * scale) | (upper <= 1.0e-2 * scale),
        lanczos_median,
        trace_center,
    )
    eigenvalues = torch.linalg.eigvalsh(projected)
    distance = (eigenvalues - center[:, None]).abs().amax(dim=1)
    radius = RADIUS * torch.maximum(
        (lower - center).abs(), (upper - center).abs()
    ).clamp_min(1.0e-20)
    normalized = distance / radius
    return {
        "factor": RADIUS,
        "normalized_abs_eigenvalue_max": float(normalized.amax().item()),
        "normalized_abs_eigenvalue_batch_median": float(normalized.median().item()),
        "sqrt3": 3.0**0.5,
        "inside_newton_sqrt3_domain": bool(
            normalized.amax().item() < 3.0**0.5
        ),
        "minimum_factor_for_observed_sqrt3_domain": float(
            (distance / scale.new_tensor(3.0**0.5) /
             torch.maximum((lower - center).abs(), (upper - center).abs())
             .clamp_min(1.0e-20)).amax().item()
        ),
        "batch": batch,
    }


@torch.no_grad()
def main():
    if base.source_hash() != EXPECTED_HASH:
        raise RuntimeError(f"submission changed: {base.source_hash()}")
    queue = base.assert_default_queue()
    device = base.device_record()
    prior = json.loads(
        (ROOT / "results/bw473_dense512_split320_sign6_radius.json").read_text()
    )
    dense = base.matrix("dense", base.DENSE_DECLARED_SEED)
    projected = base.capture_projected_simple(dense)
    domain = domain_record(projected)

    raw_error = None
    try:
        raw_output = CANDIDATE(projected)
        raw_good, raw_message = check_implementation(projected, raw_output)
        finite = bool(
            torch.isfinite(raw_output[0]).all().item()
            and torch.isfinite(raw_output[1]).all().item()
        )
    except Exception as error:
        torch.cuda.synchronize()
        raw_output = None
        raw_good = False
        raw_message = "candidate raised during raw split"
        finite = False
        raw_error = f"{type(error).__name__}: {error}"
    # Production raw split also stops at the orthogonality gate and relies on
    # the outer n512 Newton step.  Reject new eigen/reconstruction failures,
    # but allow the same raw orthogonality-only status.
    raw_parent_repair_compatible = bool(
        finite
        and (
            raw_good
            or raw_message.startswith("Q is not orthogonal enough")
        )
    )
    actual = (
        base.correctness_record(dense, CANDIDATE)
        if raw_parent_repair_compatible
        else {
            "good": False,
            "message": "not run because raw split is not parent-repair compatible",
            "metrics": {},
            "coverage": None,
            "no_fallback": False,
            "passed": False,
        }
    )
    result = {
        "experiment": "BW473-radius11",
        "created_unix": time.time(),
        "submission_sha256": base.source_hash(),
        "device": device,
        "queue": queue,
        "candidate": "E083 split320 radius1.1 sign6",
        "prior_radius_1p0_0p9_0p8": {
            "result": "results/bw473_dense512_split320_sign6_radius.json",
            "decision": prior["decision"],
            "stable_domain": prior["stable_domain"],
        },
        "scope": {
            "homogeneous_dense512_only": True,
            "mixed512_zero_coverage": prior["scope"]["mixed512_current_coverage"],
            "mixed_backend_unchanged": True,
            "submission_modified": False,
        },
        "stable_domain": domain,
        "raw_split": {
            "good": bool(raw_good),
            "message": raw_message,
            "finite": finite,
            "error": raw_error,
            "parent_repair_compatible": raw_parent_repair_compatible,
        },
        "parent_actual": actual,
        "rotation_campaign": None,
        "raw_timing": None,
        "parent_timing": None,
    }
    if not domain["inside_newton_sqrt3_domain"]:
        result["decision"] = "REJECT_RADIUS11_OUTSIDE_STABLE_DOMAIN"
        write_result(result)
        return
    if not raw_parent_repair_compatible or not actual["passed"]:
        result["decision"] = "REJECT_RADIUS11_SIGN6_ACTUAL"
        write_result(result)
        print(json.dumps({"result": str(RESULT_PATH), "decision": result["decision"]}, indent=2))
        return

    actual_metrics = actual["metrics"]
    worst = {
        key: {"value": value, "case": "actual"}
        for key, value in actual_metrics.items()
    }
    accepted = []
    exclusions = []
    records = []
    for attempted_index, global_seed in enumerate(base.ROTATION_POOL):
        if len(accepted) >= base.REQUIRED_ROTATIONS:
            break
        declared = evaluator._combine(base.DENSE_DECLARED_SEED, global_seed)
        rotated = base.matrix("dense", declared)
        baseline = base.correctness_record(rotated, sub._e083_split320)
        if not baseline["passed"]:
            exclusions.append(
                {
                    "attempted_index": attempted_index,
                    "global_seed": global_seed,
                    "declared_seed": declared,
                    "effective_seed": benchmark_input_seed(declared),
                    "baseline": baseline,
                }
            )
            print(f"baseline exclusion global_seed={global_seed}", flush=True)
            del rotated
            continue
        selected = base.correctness_record(rotated, CANDIDATE)
        row = {
            "global_seed": global_seed,
            "declared_seed": declared,
            "effective_seed": benchmark_input_seed(declared),
            "baseline": baseline,
            "candidate": selected,
        }
        records.append(row)
        print(
            f"rotation accepted={len(accepted) + int(selected['passed']):02d}/"
            f"{base.REQUIRED_ROTATIONS} global_seed={global_seed} "
            f"passed={selected['passed']} {selected['message']}",
            flush=True,
        )
        if not selected["passed"]:
            result["rotation_campaign"] = {
                "passed": False,
                "accepted": accepted,
                "records": records,
                "baseline_exclusions": exclusions,
            }
            result["decision"] = "REJECT_RADIUS11_SIGN6_ROTATION"
            write_result(result)
            return
        accepted.append(global_seed)
        for key, value in selected["metrics"].items():
            if value > worst[key]["value"]:
                worst[key] = {"value": value, "case": f"rotation_{global_seed}"}
        del rotated
    if len(accepted) != base.REQUIRED_ROTATIONS:
        raise RuntimeError("rotation pool exhausted")
    margins = {}
    for key, gate in base.CHECKER_GATES.items():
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

    foreign = base.foreign_gpu_processes(device["uuid"])
    if foreign:
        raise RuntimeError(f"GPU2 not exclusive: {foreign}")
    result["foreign_gpu_processes_before_timing"] = foreign
    result["raw_timing"] = base.paired(
        lambda: sub._e083_split320(projected),
        lambda: CANDIDATE(projected),
        32,
    )
    result["parent_timing"] = base.paired(
        lambda: base.parent(dense, sub._e083_split320, track=False)[0],
        lambda: base.parent(dense, CANDIDATE, track=False)[0],
        32,
    )
    gate = bool(
        result["parent_timing"]["paired_reduction_percent"] >= 0.5
        and result["parent_timing"]["independent_reduction_percent"] >= 0.0
    )
    result["parent_gate_percent"] = 0.5
    result["parent_gate_passed"] = gate
    result["decision"] = (
        "PROMOTE_HOMOGENEOUS_DENSE512_ONLY"
        if gate
        else "REJECT_BELOW_0.5_PERCENT_PARENT_GATE"
    )
    write_result(result)
    print(
        json.dumps(
            {
                "result": str(RESULT_PATH),
                "decision": result["decision"],
                "raw_timing": result["raw_timing"],
                "parent_timing": result["parent_timing"],
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
