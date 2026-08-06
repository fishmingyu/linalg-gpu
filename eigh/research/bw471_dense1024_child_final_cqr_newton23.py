"""BW471 follow-up: two/three Newton steps for the final child CQR.

The one-step result is consumed from the prior BW471 report and is not rerun
as a parent candidate.  This script recaptures the production checkpoint,
records the Gram spectrum after each offline Newton step, then screens only
two- and three-step route-local candidates.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time
from typing import Any

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import research.bw471_dense1024_child_final_cqr_newton as bw471
import submission as sub
from reference import check_implementation
from utils import clear_l2_cache


RESULT_PATH = ROOT / "results/bw471_dense1024_child_final_cqr_newton23.json"
EXPECTED_HASH = "55c90e01631c9d5ddc9fc08efe2d3986c323768b36d1131fd12e9d5207c58c1d"
CHECKPOINT_REDUCTION_GATE_PERCENT = 20.0
PARENT_REDUCTION_GATE_PERCENT = 0.5


def write_result(result: dict[str, Any]):
    RESULT_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULT_PATH.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")


@torch.no_grad()
def newton_steps(
    matrix: torch.Tensor,
    steps: int,
    *,
    trace_scale_first: bool = False,
) -> torch.Tensor:
    if steps < 1:
        raise ValueError("steps must be positive")
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("high")
    try:
        result = matrix
        for step in range(steps):
            gram = result.mT @ result
            if step == 0 and trace_scale_first:
                mean = gram.diagonal(dim1=-2, dim2=-1).mean(dim=-1)
                inverse = mean.clamp_min(1.0e-20).rsqrt()
                result = result * inverse[:, None, None]
                gram = gram * inverse.square()[:, None, None]
            gram.mul_(-0.5)
            gram.diagonal(dim1=-2, dim2=-1).add_(1.5)
            result = result @ gram
        return result
    finally:
        torch.set_float32_matmul_precision(previous)


def spectrum_health(matrix: torch.Tensor) -> dict[str, Any]:
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    gram = matrix.mT @ matrix
    torch.set_float32_matmul_precision(previous)
    eigenvalues = torch.linalg.eigvalsh(gram)
    minima = eigenvalues[:, 0]
    maxima = eigenvalues[:, -1]
    diagonal = gram.diagonal(dim1=-2, dim2=-1)
    off_diagonal = gram - torch.diag_embed(diagonal)
    identity = torch.eye(
        gram.shape[-1], device=gram.device, dtype=gram.dtype
    ).expand_as(gram)
    residual = gram - identity
    positive_minima = minima.clamp_min(1.0e-30)
    return {
        "lambda_min_global": float(minima.amin().item()),
        "lambda_min_batch_median": float(minima.median().item()),
        "lambda_max_global": float(maxima.amax().item()),
        "lambda_max_batch_median": float(maxima.median().item()),
        "condition_max": float((maxima / positive_minima).amax().item()),
        "trace_mean_min": float(diagonal.mean(dim=-1).amin().item()),
        "trace_mean_max": float(diagonal.mean(dim=-1).amax().item()),
        "diagonal_min": float(diagonal.amin().item()),
        "diagonal_max": float(diagonal.amax().item()),
        "off_diagonal_amax": float(off_diagonal.abs().amax().item()),
        "identity_residual_amax": float(residual.abs().amax().item()),
        "identity_residual_l1_max": float(
            torch.linalg.matrix_norm(residual, ord=1).amax().item()
        ),
        "newton_stable_domain_lambda_max_lt_3": bool(maxima.amax().item() < 3.0),
        "positive_gram": bool(minima.amin().item() > 0.0),
    }


@torch.no_grad()
def capture_target(data: torch.Tensor) -> torch.Tensor:
    original = sub._e084_cholesky_orthonormalize256
    calls = {"value": 0}
    target = {"value": None}

    def wrapper(matrix: torch.Tensor, **kwargs):
        call = calls["value"]
        calls["value"] += 1
        if call == 1:
            target["value"] = matrix.clone()
        return original(matrix, **kwargs)

    sub._e084_cholesky_orthonormalize256 = wrapper
    try:
        bw471.production(data)
        torch.cuda.synchronize()
    finally:
        sub._e084_cholesky_orthonormalize256 = original
    if calls["value"] != 2 or target["value"] is None:
        raise RuntimeError(f"unexpected child CQR capture schedule {calls}")
    return target["value"]


class Adapter:
    original = sub._e084_cholesky_orthonormalize256

    def __init__(self, steps: int, trace_scale_first: bool, track: bool):
        self.steps = steps
        self.trace_scale_first = trace_scale_first
        self.track = track
        self.calls = 0
        self.targeted_calls = 0
        self.records = []

    @torch.no_grad()
    def __call__(self, matrix: torch.Tensor, **kwargs):
        call = self.calls
        self.calls += 1
        targeted = call == 1
        if targeted:
            self.targeted_calls += 1
        if self.track:
            self.records.append(
                {
                    "zero_based_call": call,
                    "shape": list(matrix.shape),
                    "gram_precision": kwargs.get("gram_precision", "highest"),
                    "targeted": targeted,
                }
            )
        if targeted:
            return newton_steps(
                matrix,
                self.steps,
                trace_scale_first=self.trace_scale_first,
            )
        return Adapter.original(matrix, **kwargs)


@contextlib.contextmanager
def patched(steps: int, trace_scale_first: bool, track: bool):
    original = sub._e084_cholesky_orthonormalize256
    Adapter.original = original
    adapter = Adapter(steps, trace_scale_first, track)
    sub._e084_cholesky_orthonormalize256 = adapter
    try:
        yield adapter
    finally:
        sub._e084_cholesky_orthonormalize256 = original


@torch.no_grad()
def candidate(
    data: torch.Tensor,
    steps: int,
    *,
    trace_scale_first: bool,
    track: bool,
):
    if tuple(data.shape) != (60, 1024, 1024):
        raise RuntimeError(f"candidate restricted to pure dense1024: {tuple(data.shape)}")
    eigh_shapes = []
    original_eigh = torch.linalg.eigh

    def counted_eigh(matrix, *args, **kwargs):
        eigh_shapes.append(list(matrix.shape))
        return original_eigh(matrix, *args, **kwargs)

    if track:
        torch.linalg.eigh = counted_eigh
    try:
        with patched(steps, trace_scale_first, track) as adapter:
            output = sub.custom_kernel(data)
    finally:
        if track:
            torch.linalg.eigh = original_eigh
    coverage = {
        "child_cqr_calls": adapter.calls,
        "targeted_calls": adapter.targeted_calls,
        "records": adapter.records,
        "torch_linalg_eigh_shapes": eigh_shapes,
        "single_specialized_attempt": adapter.calls == 2,
        "no_exact_eigh_repair": not any(
            len(shape) == 3 and shape[-2:] == [1024, 1024]
            for shape in eigh_shapes
        ) if track else None,
    }
    return output, coverage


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
def checkpoint_pair(
    matrix: torch.Tensor,
    steps: int,
    trace_scale_first: bool,
    pairs: int = 16,
) -> dict[str, Any]:
    original = sub._e084_cholesky_orthonormalize256

    def production():
        return original(
            matrix,
            passes=1,
            ridge=1.0e-6,
            final_ridge=1.0e-8,
            gram_precision="high",
        )

    def selected():
        return newton_steps(
            matrix, steps, trace_scale_first=trace_scale_first
        )

    for _ in range(2):
        production()
        selected()
    torch.cuda.synchronize()
    production_samples = []
    candidate_samples = []
    deltas = []
    for pair in range(pairs):
        if pair % 2 == 0:
            p = timed_once(production)
            c = timed_once(selected)
        else:
            c = timed_once(selected)
            p = timed_once(production)
        production_samples.append(p)
        candidate_samples.append(c)
        deltas.append(c - p)
    p_med = statistics.median(production_samples)
    c_med = statistics.median(candidate_samples)
    delta_med = statistics.median(deltas)
    return {
        "pairs": pairs,
        "production_samples_ms": production_samples,
        "candidate_samples_ms": candidate_samples,
        "paired_candidate_minus_production_ms": deltas,
        "production_median_ms": p_med,
        "candidate_median_ms": c_med,
        "paired_delta_median_ms": delta_med,
        "independent_reduction_percent": 100.0 * (p_med - c_med) / p_med,
        "paired_reduction_percent": 100.0 * (-delta_med) / p_med,
    }


@torch.no_grad()
def run_screen(result: dict[str, Any]) -> int | None:
    _, _, data = bw471.make_case(None)
    bw471.production(data)
    torch.cuda.synchronize()
    target = capture_target(data)

    stages = {"input": spectrum_health(target)}
    current = target
    for step in range(1, 4):
        current = newton_steps(current, 1, trace_scale_first=False)
        stages[f"after_step_{step}"] = spectrum_health(current)
    input_health = stages["input"]
    # Scalar scaling is only needed when the captured input is outside the
    # mathematical Newton domain.  The decision and raw spectrum are saved.
    # Gram is PSD by construction; a tiny negative eigvalsh value can only be
    # roundoff and scalar scaling cannot repair a true null direction.  Scale
    # solely when the upper endpoint is outside Newton's lambda < 3 domain.
    trace_scale_first = not input_health[
        "newton_stable_domain_lambda_max_lt_3"
    ]
    result["checkpoint_spectrum"] = {
        "unscaled_stages": stages,
        "trace_scale_first_selected": trace_scale_first,
        "selection_rule": "trace-scale only if captured Gram lambda_max >= 3",
    }

    screens = {}
    eligible = []
    for steps in (2, 3):
        pair = checkpoint_pair(target, steps, trace_scale_first)
        output, coverage = candidate(
            data,
            steps,
            trace_scale_first=trace_scale_first,
            track=True,
        )
        good, message = check_implementation(data, output)
        metrics = bw471.parse_metrics(message) if good else {}
        no_fallback = bool(
            coverage["single_specialized_attempt"]
            and coverage["targeted_calls"] == 1
            and coverage["no_exact_eigh_repair"]
        )
        checkpoint_gate = bool(
            pair["independent_reduction_percent"] >= CHECKPOINT_REDUCTION_GATE_PERCENT
            and pair["paired_reduction_percent"] >= CHECKPOINT_REDUCTION_GATE_PERCENT
        )
        passed = bool(good and no_fallback and checkpoint_gate)
        row = {
            "steps": steps,
            "trace_scale_first": trace_scale_first,
            "checkpoint_timing": pair,
            "checkpoint_gate_percent": CHECKPOINT_REDUCTION_GATE_PERCENT,
            "checkpoint_gate_passed": checkpoint_gate,
            "actual_checker": {"good": bool(good), "message": message, "metrics": metrics},
            "coverage": coverage,
            "actual_no_fallback": no_fallback,
            "eligible": passed,
        }
        screens[str(steps)] = row
        print(
            f"screen steps={steps} no_fallback={no_fallback} "
            f"checkpoint_reduction={pair['paired_reduction_percent']:.3f}% "
            f"checker={good} {message}",
            flush=True,
        )
        if passed:
            eligible.append(steps)
        del output
    selected = min(eligible, default=None)
    result["actual_screens"] = screens
    result["selected_steps"] = selected
    if selected is None:
        result["decision"] = "REJECT_NEWTON23_ACTUAL_OR_CHECKPOINT_GATE"
        result["rotation_campaign"] = {
            "run": False,
            "reason": "neither two nor three steps passed actual no-fallback plus 20% checkpoint gate",
        }
        result["performance"] = {
            "run": False,
            "reason": "gated on actual and 12 rotations",
        }
    write_result(result)
    del data, target, current
    return selected


@torch.no_grad()
def run_rotations(result: dict[str, Any], steps: int) -> bool:
    trace_scale_first = bool(
        result["checkpoint_spectrum"]["trace_scale_first_selected"]
    )
    records = []
    exclusions = []
    accepted = []
    actual_metrics = result["actual_screens"][str(steps)]["actual_checker"]["metrics"]
    worst = {
        key: {"value": value, "case": "actual"}
        for key, value in actual_metrics.items()
    }
    for attempted_index, global_seed in enumerate(bw471.ROTATION_POOL):
        if len(accepted) >= bw471.REQUIRED_ROTATIONS:
            break
        declared, effective, data = bw471.make_case(global_seed)
        label = f"rotation_{global_seed}"
        try:
            baseline = bw471.production(data)
            torch.cuda.synchronize()
            del baseline
        except Exception as error:
            exclusions.append(
                {
                    "attempted_index": attempted_index,
                    "global_seed": global_seed,
                    "declared_seed": declared,
                    "effective_seed": effective,
                    "exception_type": type(error).__name__,
                    "exception": str(error),
                    "reason": "production parent failed before candidate comparison",
                }
            )
            print(f"baseline exclusion {label}: {error!r}", flush=True)
            del data
            continue
        output, coverage = candidate(
            data,
            steps,
            trace_scale_first=trace_scale_first,
            track=True,
        )
        good, message = check_implementation(data, output)
        metrics = bw471.parse_metrics(message) if good else {}
        no_fallback = bool(
            coverage["single_specialized_attempt"]
            and coverage["targeted_calls"] == 1
            and coverage["no_exact_eigh_repair"]
        )
        passed = bool(good and no_fallback)
        record = {
            "label": label,
            "global_seed": global_seed,
            "declared_seed": declared,
            "effective_seed": effective,
            "good": bool(good),
            "message": message,
            "metrics": metrics,
            "coverage": coverage,
            "no_fallback": no_fallback,
            "passed": passed,
        }
        records.append(record)
        print(
            f"rotation accepted={len(accepted) + int(passed):02d}/"
            f"{bw471.REQUIRED_ROTATIONS} {label} passed={passed} {message}",
            flush=True,
        )
        if not passed:
            result["rotation_campaign"] = {
                "run": True,
                "passed": False,
                "records": records,
                "baseline_exclusions": exclusions,
            }
            result["decision"] = "REJECT_ROTATION_OR_FALLBACK"
            result["performance"] = {
                "run": False,
                "reason": "rotation campaign failed",
            }
            write_result(result)
            return False
        accepted.append(global_seed)
        for key, value in metrics.items():
            if value > worst[key]["value"]:
                worst[key] = {"value": value, "case": label}
        del data, output
    if len(accepted) != bw471.REQUIRED_ROTATIONS:
        raise RuntimeError("rotation pool exhausted")
    margins = {}
    for key, gate in bw471.CHECKER_GATES.items():
        value = worst[key]["value"]
        margins[key] = {
            "gate": gate,
            "worst": value,
            "remaining": gate - value,
            "fraction_used": value / gate,
            "case": worst[key]["case"],
        }
    result["rotation_campaign"] = {
        "run": True,
        "passed": True,
        "actual_plus_rotations": 1 + len(accepted),
        "accepted_global_seeds": accepted,
        "baseline_exclusions": exclusions,
        "worst_metrics": worst,
        "checker_gate_margins": margins,
        "records": records,
    }
    write_result(result)
    return True


def foreign_gpu_processes(uuid: str) -> list[dict[str, Any]]:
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
def run_performance(result: dict[str, Any], steps: int, pairs: int):
    if pairs < 32:
        raise RuntimeError("at least 32 parent pairs required")
    if not result.get("rotation_campaign", {}).get("passed"):
        raise RuntimeError("performance requires actual plus 12 rotations")
    trace_scale_first = bool(
        result["checkpoint_spectrum"]["trace_scale_first_selected"]
    )
    _, _, data = bw471.make_case(None)
    for _ in range(3):
        bw471.production(data)
        candidate(
            data, steps, trace_scale_first=trace_scale_first, track=False
        )
    torch.cuda.synchronize()
    foreign = foreign_gpu_processes(bw471.device_record()["uuid"])
    if foreign:
        raise RuntimeError(f"GPU not exclusive: {foreign}")
    production_samples = []
    candidate_samples = []
    deltas = []
    orders = []
    for pair in range(pairs):
        if pair % 2 == 0:
            order = "production,candidate"
            p = timed_once(lambda: bw471.production(data))
            c = timed_once(
                lambda: candidate(
                    data, steps, trace_scale_first=trace_scale_first, track=False
                )[0]
            )
        else:
            order = "candidate,production"
            c = timed_once(
                lambda: candidate(
                    data, steps, trace_scale_first=trace_scale_first, track=False
                )[0]
            )
            p = timed_once(lambda: bw471.production(data))
        production_samples.append(p)
        candidate_samples.append(c)
        deltas.append(c - p)
        orders.append(order)
        print(
            f"pair {pair + 1:02d}/{pairs} {order} production={p:.6f} "
            f"candidate={c:.6f} delta={c-p:+.6f}",
            flush=True,
        )
    p_med = statistics.median(production_samples)
    c_med = statistics.median(candidate_samples)
    delta_med = statistics.median(deltas)
    independent = 100.0 * (p_med - c_med) / p_med
    paired = 100.0 * (-delta_med) / p_med
    passed = paired >= PARENT_REDUCTION_GATE_PERCENT and independent >= 0.0
    result["performance"] = {
        "run": True,
        "pairs": pairs,
        "alternating_ab_ba": True,
        "cold_l2_each_invocation": True,
        "foreign_gpu_processes_before_timing": foreign,
        "production_samples_ms": production_samples,
        "candidate_samples_ms": candidate_samples,
        "paired_candidate_minus_production_ms": deltas,
        "orders": orders,
        "production_median_ms": p_med,
        "candidate_median_ms": c_med,
        "paired_delta_median_ms": delta_med,
        "independent_median_reduction_percent": independent,
        "paired_reduction_percent": paired,
        "candidate_faster_pairs": sum(delta < 0.0 for delta in deltas),
        "promotion_gate_percent": PARENT_REDUCTION_GATE_PERCENT,
        "passed_gate": passed,
    }
    result["decision"] = (
        "PROMOTE_PURE_DENSE_ROUTE_LOCAL_ONLY"
        if passed
        else "REJECT_BELOW_0.5_PERCENT_PARENT_GATE"
    )
    write_result(result)


def initial_result() -> dict[str, Any]:
    prior = json.loads(
        (ROOT / "results/bw471_dense1024_child_final_cqr_newton.json").read_text()
    )
    return {
        "experiment": "BW471-newton23",
        "candidate_family": "child final high-complement CQR -> 2/3 TF32 Newton-Schulz",
        "created_unix": time.time(),
        "submission_sha256": bw471.source_hash(),
        "requested_followup_base_sha256": (
            "26f0c0c0bfb48e494e33638cd7f776971fbf4fac9d507e4f38455c495b0ffceb"
        ),
        "base_drift_audit": (
            "26f0->55c90 is geometric1024 active352 CUDA completion; "
            "pure dense1024 parent and CQR schedule are unchanged"
        ),
        "device": bw471.device_record(),
        "queue": bw471.assert_default_queue(),
        "scope": {
            "pure_dense1024_only": True,
            "mixed_unchanged": True,
            "e503_dense2048_unchanged": True,
            "submission_modified": False,
            "default_queue_no_streams": True,
        },
        "prior_one_step_consumed_not_rerun": {
            "source_result": "results/bw471_dense1024_child_final_cqr_newton.json",
            "decision": prior["decision"],
            "checkpoint_production_median_ms": prior["attribution"]["target_checkpoint_pair"]["production_median_ms"],
            "checkpoint_candidate_median_ms": prior["attribution"]["target_checkpoint_pair"]["candidate_median_ms"],
            "candidate_output_gram_health": prior["attribution"]["checkpoints"][-1]["candidate_output_gram_health"],
            "certificate_exact_eigh_shapes": prior["candidate_actual"]["coverage"]["torch_linalg_eigh_shapes"],
        },
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("screen", "correctness", "performance", "all"), default="all")
    parser.add_argument("--pairs", type=int, default=32)
    args = parser.parse_args()
    if bw471.source_hash() != EXPECTED_HASH:
        raise RuntimeError(
            f"submission hash changed: expected {EXPECTED_HASH}, got {bw471.source_hash()}"
        )
    if args.phase in ("correctness", "performance"):
        result = json.loads(RESULT_PATH.read_text())
        if result["submission_sha256"] != bw471.source_hash():
            raise RuntimeError("submission hash changed since screen")
        bw471.assert_default_queue()
        selected = result.get("selected_steps")
        if selected is None:
            raise RuntimeError("no eligible actual candidate")
    else:
        result = initial_result()
        selected = None
    if args.phase in ("screen", "all"):
        selected = run_screen(result)
        if selected is None:
            print(json.dumps({"decision": result["decision"], "result": str(RESULT_PATH)}, indent=2))
            return
    assert selected is not None
    if args.phase in ("correctness", "all"):
        if not run_rotations(result, int(selected)):
            print(json.dumps({"decision": result["decision"], "result": str(RESULT_PATH)}, indent=2))
            return
    if args.phase in ("performance", "all"):
        run_performance(result, int(selected), args.pairs)
    print(
        json.dumps(
            {
                "decision": result.get("decision"),
                "selected_steps": result.get("selected_steps"),
                "result": str(RESULT_PATH),
                "performance": result.get("performance"),
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
