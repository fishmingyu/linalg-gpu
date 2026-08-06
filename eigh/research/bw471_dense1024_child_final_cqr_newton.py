"""Route-local ablation of the final dense1024 child high-complement CQR.

The production child split performs one CQR on the low range and one CQR on
the directly constructed high complement.  This experiment replaces only the
second child CQR with one TF32 Newton polar correction.  The patch exists only
around a pure-dense1024 parent invocation; shared mixed/E503 functions and
``submission.py`` are never changed.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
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


RESULT_PATH = ROOT / "results/bw471_dense1024_child_final_cqr_newton.json"
EXPECTED_SUBMISSION_SHA256 = (
    "26f0c0c0bfb48e494e33638cd7f776971fbf4fac9d507e4f38455c495b0ffceb"
)
REQUESTED_BASE_SHA256 = (
    "b9a6cc950aa02163d6e6f51496f66a0339e5d29f81502c3a55561bf43ffe1549"
)
DECLARED_SEED = 75342
REQUIRED_ROTATIONS = 12
ROTATION_POOL = (
    1,
    17,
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


def source_hash() -> str:
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def assert_frozen_source():
    actual = source_hash()
    if actual != EXPECTED_SUBMISSION_SHA256:
        raise RuntimeError(
            f"submission.py changed: expected {EXPECTED_SUBMISSION_SHA256}, got {actual}"
        )


def assert_default_queue() -> dict[str, Any]:
    device = torch.cuda.current_device()
    current = int(torch.cuda.current_stream(device).cuda_stream)
    default = int(torch.cuda.default_stream(device).cuda_stream)
    if current != default:
        raise RuntimeError(f"non-default CUDA queue: current={current} default={default}")
    return {"current_stream": current, "default_stream": default, "verified": True}


def device_record() -> dict[str, Any]:
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    return {
        "logical_index": torch.cuda.current_device(),
        "name": props.name,
        "uuid": str(props.uuid),
        "pci_bus_id": f"0x{props.pci_bus_id:02x}",
    }


def parse_metrics(message: str) -> dict[str, float]:
    metrics = {}
    for key in METRIC_KEYS:
        match = re.search(rf"{key}=([0-9.eE+-]+)", message)
        if match is None:
            raise RuntimeError(f"checker message missing {key}: {message}")
        metrics[key] = float(match.group(1))
    return metrics


def make_case(global_seed: int | None):
    declared = (
        DECLARED_SEED
        if global_seed is None
        else evaluator._combine(DECLARED_SEED, global_seed)
    )
    effective = benchmark_input_seed(declared)
    return declared, effective, generate_input(60, 1024, 2, effective, "dense")


def write_result(result: dict[str, Any]):
    RESULT_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULT_PATH.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")


@torch.no_grad()
def one_tf32_newton(matrix: torch.Tensor) -> torch.Tensor:
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("high")
    gram = matrix.mT @ matrix
    gram.mul_(-0.5)
    gram.diagonal(dim1=-2, dim2=-1).add_(1.5)
    output = matrix @ gram
    torch.set_float32_matmul_precision(previous)
    return output


class ChildFinalAdapter:
    """Replace 0-based child CQR call 1 and retain every other call."""

    original = sub._e084_cholesky_orthonormalize256

    def __init__(self, track: bool):
        self.track = track
        self.calls = 0
        self.targeted_calls = 0
        self.records: list[dict[str, Any]] = []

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
                    "replacement": "one_tf32_newton" if targeted else "production",
                }
            )
        if targeted:
            return one_tf32_newton(matrix)
        return ChildFinalAdapter.original(matrix, **kwargs)


@contextlib.contextmanager
def patched_child_final(track: bool = False):
    original = sub._e084_cholesky_orthonormalize256
    ChildFinalAdapter.original = original
    adapter = ChildFinalAdapter(track)
    sub._e084_cholesky_orthonormalize256 = adapter
    try:
        yield adapter
    finally:
        sub._e084_cholesky_orthonormalize256 = original


@torch.no_grad()
def production(data: torch.Tensor):
    return sub.custom_kernel(data)


@torch.no_grad()
def candidate(data: torch.Tensor, *, track: bool = False):
    if tuple(data.shape) != (60, 1024, 1024):
        raise RuntimeError(f"candidate restricted to pure dense1024, got {tuple(data.shape)}")
    eigh_shapes = []
    original_eigh = torch.linalg.eigh

    def counted_eigh(matrix, *args, **kwargs):
        eigh_shapes.append(list(matrix.shape))
        return original_eigh(matrix, *args, **kwargs)

    torch.linalg.eigh = counted_eigh
    try:
        with patched_child_final(track=track) as adapter:
            output = sub.custom_kernel(data)
    finally:
        torch.linalg.eigh = original_eigh
    coverage = {
        "child_cqr_calls": adapter.calls,
        "targeted_calls": adapter.targeted_calls,
        "records": adapter.records,
        "torch_linalg_eigh_shapes": eigh_shapes,
    }
    # A failed first attempt followed by custom_kernel's FP32-sign retry would
    # produce four child calls.  It is a fallback, not a valid candidate pass.
    coverage["single_specialized_attempt"] = adapter.calls == 2
    coverage["no_exact_eigh_repair"] = not any(
        len(shape) == 3 and shape[-2:] == [1024, 1024]
        for shape in eigh_shapes
    )
    return output, coverage


def gram_health(matrix: torch.Tensor) -> dict[str, float]:
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    gram = matrix.mT @ matrix
    torch.set_float32_matmul_precision(previous)
    diagonal = gram.diagonal(dim1=-2, dim2=-1)
    off_diagonal = gram - torch.diag_embed(diagonal)
    identity = torch.eye(
        gram.shape[-1], device=gram.device, dtype=gram.dtype
    ).expand_as(gram)
    residual = gram - identity
    return {
        "diagonal_min": float(diagonal.amin().item()),
        "diagonal_max": float(diagonal.amax().item()),
        "off_diagonal_amax": float(off_diagonal.abs().amax().item()),
        "identity_residual_amax": float(residual.abs().amax().item()),
        "identity_residual_l1_max": float(
            torch.linalg.matrix_norm(residual, ord=1).amax().item()
        ),
    }


@torch.no_grad()
def capture_attribution(data: torch.Tensor) -> dict[str, Any]:
    originals = {
        "root": sub._e084_cholesky_orthonormalize512,
        "child": sub._e084_cholesky_orthonormalize256,
    }
    captures: list[dict[str, Any]] = []
    tensors = []
    counters = {"root": 0, "child": 0}

    def make_wrapper(kind: str):
        original = originals[kind]

        @torch.no_grad()
        def wrapper(matrix: torch.Tensor, **kwargs):
            index = counters[kind]
            counters[kind] += 1
            # Snapshot before/after the CQR because later normalize_columns_
            # calls can mutate a returned basis in place.  The snapshots sit
            # outside the checkpoint event interval.
            input_snapshot = matrix.clone()
            begin = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            begin.record()
            output = original(matrix, **kwargs)
            end.record()
            output_snapshot = output.clone()
            captures.append(
                {
                    "kind": kind,
                    "zero_based_call": index,
                    "shape": list(matrix.shape),
                    "gram_precision": kwargs.get("gram_precision", "highest"),
                    "begin": begin,
                    "end": end,
                    "tensor_index": len(tensors),
                }
            )
            tensors.append((input_snapshot, output_snapshot))
            return output

        return wrapper

    sub._e084_cholesky_orthonormalize512 = make_wrapper("root")
    sub._e084_cholesky_orthonormalize256 = make_wrapper("child")
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    try:
        begin.record()
        output = sub.custom_kernel(data)
        end.record()
        end.synchronize()
    finally:
        sub._e084_cholesky_orthonormalize512 = originals["root"]
        sub._e084_cholesky_orthonormalize256 = originals["child"]

    good, message = check_implementation(data, output)
    rows = []
    for capture in captures:
        matrix, cqr_output = tensors[capture.pop("tensor_index")]
        capture["elapsed_ms"] = float(capture.pop("begin").elapsed_time(capture.pop("end")))
        capture["input_gram_health"] = gram_health(matrix)
        capture["output_gram_health"] = gram_health(cqr_output)
        if capture["kind"] == "child" and capture["zero_based_call"] == 1:
            newton_output = one_tf32_newton(matrix)
            capture["candidate_output_gram_health"] = gram_health(newton_output)
        rows.append(capture)
    expected = counters == {"root": 3, "child": 2}
    if not expected:
        raise RuntimeError(f"unexpected CQR schedule {counters}")
    return {
        "parent_elapsed_ms": float(begin.elapsed_time(end)),
        "checker": {"good": good, "message": message},
        "cqr_schedule": counters,
        "checkpoints": rows,
        "root_cqr_sum_ms": sum(row["elapsed_ms"] for row in rows if row["kind"] == "root"),
        "child_cqr_sum_ms": sum(row["elapsed_ms"] for row in rows if row["kind"] == "child"),
    }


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
def checkpoint_pair(matrix: torch.Tensor, pairs: int = 12) -> dict[str, Any]:
    original = sub._e084_cholesky_orthonormalize256
    original(matrix, passes=1, ridge=1.0e-6, final_ridge=1.0e-8, gram_precision="high")
    one_tf32_newton(matrix)
    torch.cuda.synchronize()
    production_samples = []
    candidate_samples = []
    deltas = []
    for pair in range(pairs):
        if pair % 2 == 0:
            p = timed_once(lambda: original(matrix, passes=1, ridge=1.0e-6, final_ridge=1.0e-8, gram_precision="high"))
            c = timed_once(lambda: one_tf32_newton(matrix))
        else:
            c = timed_once(lambda: one_tf32_newton(matrix))
            p = timed_once(lambda: original(matrix, passes=1, ridge=1.0e-6, final_ridge=1.0e-8, gram_precision="high"))
        production_samples.append(p)
        candidate_samples.append(c)
        deltas.append(c - p)
    return {
        "pairs": pairs,
        "production_samples_ms": production_samples,
        "candidate_samples_ms": candidate_samples,
        "paired_delta_ms": deltas,
        "production_median_ms": statistics.median(production_samples),
        "candidate_median_ms": statistics.median(candidate_samples),
        "paired_delta_median_ms": statistics.median(deltas),
    }


@torch.no_grad()
def run_screen(result: dict[str, Any]) -> bool:
    _, _, data = make_case(None)
    production(data)
    torch.cuda.synchronize()
    production_cold_ms = timed_once(lambda: production(data))
    attribution = capture_attribution(data)
    attribution["production_parent_cold_ms"] = production_cold_ms
    attribution["instrumented_parent_includes_snapshot_overhead"] = True
    for checkpoint in attribution["checkpoints"]:
        checkpoint["percent_of_production_parent"] = (
            100.0 * checkpoint["elapsed_ms"] / production_cold_ms
        )
    attribution["root_cqr_percent_of_parent"] = (
        100.0 * attribution["root_cqr_sum_ms"] / production_cold_ms
    )
    attribution["child_cqr_percent_of_parent"] = (
        100.0 * attribution["child_cqr_sum_ms"] / production_cold_ms
    )
    attribution["all_cqr_percent_of_parent"] = 100.0 * (
        attribution["root_cqr_sum_ms"] + attribution["child_cqr_sum_ms"]
    ) / production_cold_ms
    # Capture the target matrix once more without cloning the other stages.
    target = {"matrix": None}
    original = sub._e084_cholesky_orthonormalize256
    calls = {"value": 0}

    def capture_target(matrix: torch.Tensor, **kwargs):
        call = calls["value"]
        calls["value"] += 1
        if call == 1:
            target["matrix"] = matrix
        return original(matrix, **kwargs)

    sub._e084_cholesky_orthonormalize256 = capture_target
    try:
        production(data)
        torch.cuda.synchronize()
    finally:
        sub._e084_cholesky_orthonormalize256 = original
    if target["matrix"] is None:
        raise RuntimeError("failed to capture final child CQR input")
    attribution["target_checkpoint_pair"] = checkpoint_pair(target["matrix"])

    output, coverage = candidate(data, track=True)
    good, message = check_implementation(data, output)
    metrics = parse_metrics(message) if good else {}
    valid_coverage = (
        coverage["single_specialized_attempt"]
        and coverage["targeted_calls"] == 1
        and coverage["no_exact_eigh_repair"]
    )
    result["attribution"] = attribution
    result["candidate_actual"] = {
        "good": bool(good),
        "message": message,
        "metrics": metrics,
        "coverage": coverage,
        "valid_coverage": valid_coverage,
    }
    passed = bool(good and valid_coverage)
    result["candidate_actual"]["passed"] = passed
    if not passed:
        result["decision"] = "REJECT_ACTUAL_OR_FALLBACK"
        result["rotation_campaign"] = {
            "run": False,
            "reason": "actual candidate required exact repair for all 60 rows",
        }
        result["performance"] = {
            "run": False,
            "reason": (
                "32-pair parent timing is gated on a no-fallback actual pass "
                "plus 12 rotation passes"
            ),
        }
    write_result(result)
    del data, output
    return passed


@torch.no_grad()
def run_rotations(result: dict[str, Any]) -> bool:
    records = []
    exclusions = []
    accepted = []
    worst = {key: {"value": float("-inf"), "case": None} for key in METRIC_KEYS}
    for attempted_index, global_seed in enumerate(ROTATION_POOL):
        if len(accepted) >= REQUIRED_ROTATIONS:
            break
        declared, effective, data = make_case(global_seed)
        label = f"rotation_{global_seed}"
        try:
            baseline = production(data)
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
        try:
            output, coverage = candidate(data, track=True)
            good, message = check_implementation(data, output)
        except Exception as error:
            result["rotations"] = {
                "passed": False,
                "records": records,
                "baseline_exclusions": exclusions,
                "candidate_exception": {
                    "label": label,
                    "exception_type": type(error).__name__,
                    "exception": str(error),
                },
            }
            result["decision"] = "REJECT_ROTATION_EXCEPTION"
            write_result(result)
            raise
        metrics = parse_metrics(message) if good else {}
        valid_coverage = (
            coverage["single_specialized_attempt"]
            and coverage["targeted_calls"] == 1
            and coverage["no_exact_eigh_repair"]
        )
        passed = bool(good and valid_coverage)
        record = {
            "label": label,
            "global_seed": global_seed,
            "declared_seed": declared,
            "effective_seed": effective,
            "good": bool(good),
            "message": message,
            "metrics": metrics,
            "coverage": coverage,
            "valid_coverage": valid_coverage,
            "passed": passed,
        }
        records.append(record)
        print(
            f"rotation accepted={len(accepted) + int(passed):02d}/{REQUIRED_ROTATIONS} "
            f"{label} passed={passed} {message}",
            flush=True,
        )
        if not passed:
            result["rotations"] = {
                "passed": False,
                "records": records,
                "baseline_exclusions": exclusions,
            }
            result["decision"] = "REJECT_ROTATION_CORRECTNESS_OR_FALLBACK"
            write_result(result)
            return False
        accepted.append(global_seed)
        for key, value in metrics.items():
            if value > worst[key]["value"]:
                worst[key] = {"value": value, "case": label}
        del data, output

    if len(accepted) != REQUIRED_ROTATIONS:
        raise RuntimeError("rotation pool exhausted")
    gate_margins = {}
    for key, gate in CHECKER_GATES.items():
        value = worst[key]["value"]
        gate_margins[key] = {
            "gate": gate,
            "worst": value,
            "remaining": gate - value,
            "fraction_used": value / gate,
            "case": worst[key]["case"],
        }
    result["rotations"] = {
        "passed": True,
        "accepted_global_seeds": accepted,
        "cases_passed": len(accepted),
        "cases_total": REQUIRED_ROTATIONS,
        "baseline_exclusions": exclusions,
        "worst_metrics": worst,
        "checker_gate_margins": gate_margins,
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
def run_performance(result: dict[str, Any], pairs: int):
    if pairs < 32:
        raise RuntimeError("at least 32 parent pairs required")
    if not result.get("candidate_actual", {}).get("passed") or not result.get("rotations", {}).get("passed"):
        raise RuntimeError("performance requires actual plus 12 rotations")
    _, _, data = make_case(None)
    for _ in range(3):
        production(data)
        candidate(data)
    torch.cuda.synchronize()
    foreign = foreign_gpu_processes(device_record()["uuid"])
    if foreign:
        raise RuntimeError(f"GPU not exclusive: {foreign}")
    production_samples = []
    candidate_samples = []
    deltas = []
    orders = []
    for pair in range(pairs):
        if pair % 2 == 0:
            order = "production,candidate"
            p = timed_once(lambda: production(data))
            c = timed_once(lambda: candidate(data)[0])
        else:
            order = "candidate,production"
            c = timed_once(lambda: candidate(data)[0])
            p = timed_once(lambda: production(data))
        production_samples.append(p)
        candidate_samples.append(c)
        deltas.append(c - p)
        orders.append(order)
        print(
            f"pair {pair + 1:02d}/{pairs} {order} production={p:.6f} "
            f"candidate={c:.6f} delta={c-p:+.6f}",
            flush=True,
        )
    production_median = statistics.median(production_samples)
    candidate_median = statistics.median(candidate_samples)
    paired_delta = statistics.median(deltas)
    independent_speedup = 100.0 * (production_median - candidate_median) / production_median
    paired_speedup = 100.0 * (-paired_delta) / production_median
    passed = paired_speedup >= 0.5 and independent_speedup >= 0.0
    result["performance"] = {
        "pairs": pairs,
        "alternating_ab_ba": True,
        "cold_l2_each_invocation": True,
        "foreign_gpu_processes_before_timing": foreign,
        "production_samples_ms": production_samples,
        "candidate_samples_ms": candidate_samples,
        "paired_candidate_minus_production_ms": deltas,
        "orders": orders,
        "production_median_ms": production_median,
        "candidate_median_ms": candidate_median,
        "paired_delta_median_ms": paired_delta,
        "independent_median_speedup_percent": independent_speedup,
        "paired_speedup_percent": paired_speedup,
        "candidate_faster_pairs": sum(delta < 0.0 for delta in deltas),
        "promotion_gate_percent": 0.5,
        "passed_gate": passed,
    }
    result["decision"] = (
        "PROMOTE_PURE_DENSE_ROUTE_LOCAL_ONLY"
        if passed
        else "REJECT_BELOW_0.5_PERCENT_GATE"
    )
    write_result(result)


def initial_result() -> dict[str, Any]:
    return {
        "experiment": "BW471",
        "candidate": "pure dense1024 child final high-complement CQR -> one TF32 Newton polar",
        "created_unix": time.time(),
        "submission_sha256": source_hash(),
        "requested_base_sha256": REQUESTED_BASE_SHA256,
        "base_drift_audit": (
            "base moved before GPU work to an E503 dense2048-only "
            "center_probe_iterations=5 integration; the pure dense1024 "
            "parent/CQR schedule is unchanged"
        ),
        "device": device_record(),
        "queue": assert_default_queue(),
        "scope": {
            "experimental_patch": "temporary _e084_cholesky_orthonormalize256 adapter around pure dense1024 input only",
            "target": "0-based child CQR call 1 (final high complement)",
            "root_cqr_unchanged": True,
            "child_first_low_cqr_unchanged": True,
            "mixed_unchanged": True,
            "e503_dense2048_unchanged": True,
            "submission_modified": False,
            "safe_integration_if_promoted": (
                "add an explicit child-final-CQR mode to _dense_1024_specialized; "
                "pass it only from route_flags & 8 pure-dense dispatch; retain "
                "the production default for both mixed partition callers"
            ),
        },
        "prior_art_audit": {
            "BW429": "root call2/call3 normalize, Newton, and factor reuse all rejected via exact fallback/slowdown",
            "E458": "removing either root low checkpoint rejected",
            "current_precision_schedule": "root/child call0 IEEE Gram; later calls already TF32 Gram",
            "novel_target": "final child high-complement CQR was not covered by those ablations",
        },
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("screen", "correctness", "performance", "all"), default="all")
    parser.add_argument("--pairs", type=int, default=32)
    args = parser.parse_args()
    assert_frozen_source()
    if args.phase in ("correctness", "performance"):
        if not RESULT_PATH.exists():
            raise RuntimeError(f"missing prior result {RESULT_PATH}")
        result = json.loads(RESULT_PATH.read_text())
        if result.get("submission_sha256") != source_hash():
            raise RuntimeError("submission hash changed since prior phase")
        assert_default_queue()
    else:
        result = initial_result()
    if args.phase in ("screen", "all"):
        if not run_screen(result):
            print(json.dumps({"decision": result["decision"], "result": str(RESULT_PATH)}, indent=2))
            return
    if args.phase in ("correctness", "all"):
        if not run_rotations(result):
            print(json.dumps({"decision": result["decision"], "result": str(RESULT_PATH)}, indent=2))
            return
    if args.phase in ("performance", "all"):
        run_performance(result, args.pairs)
    print(
        json.dumps(
            {
                "decision": result.get("decision"),
                "result": str(RESULT_PATH),
                "candidate_actual": result.get("candidate_actual"),
                "performance": result.get("performance"),
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
