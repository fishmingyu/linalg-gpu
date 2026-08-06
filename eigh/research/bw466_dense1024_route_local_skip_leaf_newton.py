"""Validate E507's leaf-Newton ablation only on the dense1024 route.

This intentionally patches ``_dense1024_leaf_eigh`` rather than the shared
``_e208_dense1024_leaf_eigh`` implementation.  Consequently the E503
dense2048 recursion and mixed-wave pooling keep their production leaf solver.
"""

from __future__ import annotations

import argparse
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

import eval as evaluator
import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


RESULT_PATH = ROOT / "results/bw466_dense1024_route_local_skip_leaf_newton.json"
DECLARED_SEED = 75342
REQUIRED_GLOBAL_ROTATIONS = 12
GLOBAL_ROTATION_POOL = (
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
    1618033,
    271828,
    20260704,
    42424242,
)
CHECKER_GATES = {
    "scaled_eigen_residual": 200.0,
    "scaled_reconstruction_residual": 400.0,
    "scaled_orthogonality_residual": 100.0,
}
METRIC_KEYS = (
    "scaled_eigen_residual",
    "scaled_reconstruction_residual",
    "scaled_diagonalization_residual",
    "scaled_orthogonality_residual",
)


SOURCE = inspect.getsource(sub._e208_dense1024_leaf_eigh)
NEWTON_BLOCK = '''    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    gram = vectors.mT @ vectors
    gram.mul_(-0.5)
    gram.diagonal(dim1=-2, dim2=-1).add_(1.5)
    vectors = vectors @ gram
    torch.set_float32_matmul_precision(previous)
'''
if SOURCE.count(NEWTON_BLOCK) != 1:
    raise RuntimeError("the expected E507 leaf Newton block was not found exactly once")


def compile_skip_variant():
    source = SOURCE.replace(
        "def _e208_dense1024_leaf_eigh(",
        "def _bw466_e507_leaf_skip_newton(",
        1,
    ).replace(NEWTON_BLOCK, "", 1)
    namespace = dict(sub.__dict__)
    exec(source, namespace)
    return namespace["_bw466_e507_leaf_skip_newton"]


E507_SKIP = compile_skip_variant()


def submission_sha256() -> str:
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def device_record() -> dict:
    properties = torch.cuda.get_device_properties(torch.cuda.current_device())
    return {
        "logical_index": torch.cuda.current_device(),
        "name": properties.name,
        "uuid": str(properties.uuid),
        "pci_bus_id": f"0x{properties.pci_bus_id:02x}",
    }


def assert_default_queue() -> dict:
    device = torch.cuda.current_device()
    current = int(torch.cuda.current_stream(device).cuda_stream)
    default = int(torch.cuda.default_stream(device).cuda_stream)
    if current != default:
        raise RuntimeError(f"non-default CUDA queue: current={current} default={default}")
    return {"current_stream": current, "default_stream": default, "verified": True}


def parse_metrics(message: str) -> dict[str, float]:
    metrics = {}
    for key in METRIC_KEYS:
        match = re.search(rf"{key}=([0-9.eE+-]+)", message)
        if match is None:
            raise RuntimeError(f"checker message is missing {key}: {message}")
        metrics[key] = float(match.group(1))
    return metrics


class RouteLocalCandidate:
    """Patch only the leaf callback passed by the dense1024 parent."""

    def __init__(self, track: bool = False):
        self.track = track
        self.calls = 0
        self.shapes: list[list[int]] = []
        self.original_route_leaf = None
        self.shared_leaf_identity = None

    def leaf(self, leaves: torch.Tensor):
        if leaves.ndim != 3 or tuple(leaves.shape[-2:]) != (256, 256):
            raise RuntimeError(f"unexpected dense1024 leaf shape {tuple(leaves.shape)}")
        if self.track:
            self.calls += 1
            self.shapes.append(list(leaves.shape))
        return E507_SKIP(leaves)

    def __enter__(self):
        self.original_route_leaf = sub._dense1024_leaf_eigh
        self.shared_leaf_identity = sub._e208_dense1024_leaf_eigh
        sub._dense1024_leaf_eigh = self.leaf
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        sub._dense1024_leaf_eigh = self.original_route_leaf
        if sub._e208_dense1024_leaf_eigh is not self.shared_leaf_identity:
            raise RuntimeError("shared E208 leaf solver identity changed")
        return False


@torch.no_grad()
def production(data: torch.Tensor):
    return sub.custom_kernel(data)


@torch.no_grad()
def candidate(data: torch.Tensor, *, track: bool = False):
    if tuple(data.shape) != (60, 1024, 1024):
        raise RuntimeError(f"candidate is restricted to dense1024 actual shape, got {tuple(data.shape)}")
    with RouteLocalCandidate(track=track) as route:
        output = sub.custom_kernel(data)
    if track and route.calls != 1:
        raise RuntimeError(f"expected one dense1024 leaf callback, got {route.calls}")
    return output, {"calls": route.calls, "shapes": route.shapes}


def make_case(global_seed: int | None):
    declared = (
        DECLARED_SEED
        if global_seed is None
        else evaluator._combine(DECLARED_SEED, global_seed)
    )
    effective = benchmark_input_seed(declared)
    data = generate_input(60, 1024, 2, effective, "dense")
    return declared, effective, data


def write_result(result: dict):
    RESULT_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULT_PATH.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")


def static_scope_audit() -> dict:
    module_source = inspect.getsource(sub)
    dense_parent_source = inspect.getsource(sub._dense_1024_specialized)
    dense2048_source = inspect.getsource(sub._e503_large_dense_recursive512_leaf)
    mixed_partition_source = inspect.getsource(sub._mixed_1024_partitioned)
    mixed_repeated_source = inspect.getsource(sub._mixed_1024_repeated_partitioned)
    return {
        "patch_target": "submission._dense1024_leaf_eigh",
        "shared_solver_untouched": "submission._e208_dense1024_leaf_eigh",
        "dense_parent_passes_route_leaf": (
            "leaf_eigh_fn=_dense1024_leaf_eigh" in dense_parent_source
        ),
        "dense2048_calls_shared_e208_directly": (
            "_e208_dense1024_leaf_eigh(children)" in dense2048_source
        ),
        "mixed_partition_calls_dense_parent": (
            "_dense_1024_specialized(dense_data)" in mixed_partition_source
        ),
        "mixed_repeated_partition_calls_dense_parent": (
            "_dense_1024_specialized(" in mixed_repeated_source
        ),
        "route_leaf_definition_count": module_source.count("def _dense1024_leaf_eigh("),
        "route_leaf_parent_binding_count": module_source.count(
            "leaf_eigh_fn=_dense1024_leaf_eigh"
        ),
        "global_shared_call_count": module_source.count("_e208_dense1024_leaf_eigh("),
    }


def integration_assessment() -> dict:
    return {
        "safe_to_change_shared_e208": False,
        "safe_to_permanently_change_existing_dense1024_route_helper": False,
        "reason": (
            "mixed partition routes also call _dense_1024_specialized, so a "
            "global change to _dense1024_leaf_eigh would alter mixed behavior"
        ),
        "safe_route_local_plan": [
            "add a distinct dense1024-only leaf helper containing the E507 SKIP body",
            "add an explicit leaf_eigh_fn parameter to _dense_1024_specialized and pass it to dense512_manual_eigh",
            "leave the parameter default bound to the production _dense1024_leaf_eigh",
            "only the two route_flags & 8 pure-dense dispatch calls pass the E507 SKIP helper",
            "both mixed partition callers omit the argument and retain production behavior",
            "E503 dense2048 continues to call _e208_dense1024_leaf_eigh directly",
        ],
        "submission_modified_by_experiment": False,
    }


@torch.no_grad()
def run_correctness(result: dict):
    records = []
    baseline_exclusions = []
    worst = {key: {"value": float("-inf"), "case": None} for key in METRIC_KEYS}
    accepted_global_seeds = []
    seeds = (None,) + GLOBAL_ROTATION_POOL
    for attempted_index, global_seed in enumerate(seeds):
        if global_seed is not None and len(accepted_global_seeds) >= REQUIRED_GLOBAL_ROTATIONS:
            break
        declared, effective, data = make_case(global_seed)
        label = "actual" if global_seed is None else f"rotation_{global_seed}"
        # A few global rotations expose a pre-existing parent failure in the
        # boundary torch.linalg.eigh, before this candidate's leaf callback.
        # Such seeds cannot distinguish E507 from production.  Record them
        # explicitly and continue until twelve production-executable rotations
        # have validated the candidate.
        if global_seed is not None:
            try:
                baseline_output = production(data)
                torch.cuda.synchronize()
                del baseline_output
            except Exception as error:
                exclusion = {
                    "attempted_index": attempted_index,
                    "label": label,
                    "global_seed": global_seed,
                    "declared_seed": declared,
                    "effective_seed": effective,
                    "exception_type": type(error).__name__,
                    "exception": str(error),
                    "reason": "production parent failed before candidate comparison",
                }
                baseline_exclusions.append(exclusion)
                print(f"baseline_exclusion {label} {error!r}", flush=True)
                del data
                continue
        try:
            output, coverage = candidate(data, track=True)
        except Exception as error:
            result["correctness"] = {
                "passed": False,
                "records": records,
                "baseline_exclusions": baseline_exclusions,
                "candidate_exception": {
                    "label": label,
                    "global_seed": global_seed,
                    "exception_type": type(error).__name__,
                    "exception": str(error),
                },
            }
            write_result(result)
            raise
        good, message = check_implementation(data, output)
        metrics = parse_metrics(message) if good else {}
        record = {
            "index": len(records),
            "attempted_index": attempted_index,
            "label": label,
            "global_seed": global_seed,
            "declared_seed": declared,
            "effective_seed": effective,
            "good": good,
            "message": message,
            "metrics": metrics,
            "route_coverage": coverage,
        }
        records.append(record)
        if global_seed is not None:
            accepted_global_seeds.append(global_seed)
        print(
            f"correctness accepted={len(records):02d}/"
            f"{REQUIRED_GLOBAL_ROTATIONS + 1} {label} "
            f"good={good} coverage={coverage} {message}",
            flush=True,
        )
        if not good:
            result["correctness"] = {
                "passed": False,
                "records": records,
                "baseline_exclusions": baseline_exclusions,
            }
            write_result(result)
            raise RuntimeError(f"correctness failure for {label}: {message}")
        for key, value in metrics.items():
            if value > worst[key]["value"]:
                worst[key] = {"value": value, "case": label}
        del data, output

    if len(accepted_global_seeds) < REQUIRED_GLOBAL_ROTATIONS:
        result["correctness"] = {
            "passed": False,
            "records": records,
            "baseline_exclusions": baseline_exclusions,
            "error": "rotation pool exhausted before twelve production-executable seeds",
        }
        write_result(result)
        raise RuntimeError(result["correctness"]["error"])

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
    result["correctness"] = {
        "passed": True,
        "cases_passed": len(records),
        "cases_total": REQUIRED_GLOBAL_ROTATIONS + 1,
        "actual_plus_global_rotations": [
            "actual",
            *[f"global_seed={seed}" for seed in accepted_global_seeds],
        ],
        "accepted_global_seeds": accepted_global_seeds,
        "baseline_exclusions": baseline_exclusions,
        "worst_metrics": worst,
        "checker_gate_margins": gate_margins,
        "records": records,
    }
    write_result(result)


def foreign_gpu_processes(uuid: str) -> list[dict]:
    command = (
        "nvidia-smi --query-compute-apps=pid,gpu_uuid,used_memory "
        "--format=csv,noheader,nounits"
    )
    completed = subprocess.run(
        command,
        shell=True,
        check=True,
        text=True,
        capture_output=True,
    )
    foreign = []
    for line in completed.stdout.splitlines():
        fields = [field.strip() for field in line.split(",")]
        if len(fields) < 3 or fields[1] != uuid:
            continue
        pid = int(fields[0])
        if pid != os.getpid():
            foreign.append({"pid": pid, "uuid": fields[1], "used_memory_mib": fields[2]})
    return foreign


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
def run_performance(result: dict, pairs: int):
    if not result.get("correctness", {}).get("passed", False):
        raise RuntimeError("performance is gated on the complete correctness campaign")
    if pairs < 32:
        raise RuntimeError("at least 32 alternating parent pairs are required")

    _, _, data = make_case(None)
    production(data)
    candidate(data)
    production(data)
    candidate(data)
    torch.cuda.synchronize()

    uuid = device_record()["uuid"]
    foreign = foreign_gpu_processes(uuid)
    if foreign:
        raise RuntimeError(f"GPU is not exclusive before timing: {foreign}")

    production_samples = []
    candidate_samples = []
    paired_deltas = []
    orders = []
    for pair in range(pairs):
        if pair % 2 == 0:
            order = "production,candidate"
            production_ms = timed_once(lambda: production(data))
            candidate_ms = timed_once(lambda: candidate(data)[0])
        else:
            order = "candidate,production"
            candidate_ms = timed_once(lambda: candidate(data)[0])
            production_ms = timed_once(lambda: production(data))
        production_samples.append(production_ms)
        candidate_samples.append(candidate_ms)
        paired_deltas.append(candidate_ms - production_ms)
        orders.append(order)
        print(
            f"pair {pair + 1:02d}/{pairs} order={order} "
            f"production={production_ms:.6f} candidate={candidate_ms:.6f} "
            f"delta={candidate_ms - production_ms:+.6f}",
            flush=True,
        )

    production_median = statistics.median(production_samples)
    candidate_median = statistics.median(candidate_samples)
    paired_delta_median = statistics.median(paired_deltas)
    independent_speedup = 100.0 * (
        production_median - candidate_median
    ) / production_median
    paired_speedup = 100.0 * (-paired_delta_median) / production_median
    passed_gate = paired_speedup >= 0.5 and independent_speedup >= 0.0
    result["performance"] = {
        "passed_gate": passed_gate,
        "promotion_gate_percent": 0.5,
        "pairs": pairs,
        "alternating_ab_ba": True,
        "cold_l2_each_invocation": True,
        "exclusive_gpu_foreign_processes_before_timing": foreign,
        "production_samples_ms": production_samples,
        "candidate_samples_ms": candidate_samples,
        "paired_candidate_minus_production_ms": paired_deltas,
        "orders": orders,
        "production_median_ms": production_median,
        "candidate_median_ms": candidate_median,
        "paired_delta_median_ms": paired_delta_median,
        "independent_median_speedup_percent": independent_speedup,
        "paired_speedup_percent": paired_speedup,
        "candidate_faster_pairs": sum(delta < 0.0 for delta in paired_deltas),
    }
    result["decision"] = (
        "PROMOTE_ROUTE_LOCAL_ONLY" if passed_gate else "REJECT_BELOW_0.5_PERCENT_GATE"
    )
    write_result(result)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("correctness", "performance", "all"), default="all")
    parser.add_argument("--pairs", type=int, default=32)
    args = parser.parse_args()

    queue = assert_default_queue()
    result = {
        "experiment": "BW466",
        "candidate": "E507_SKIP_leaf_Newton_route_local_dense1024",
        "created_unix": time.time(),
        "submission_sha256": submission_sha256(),
        "device": device_record(),
        "queue": queue,
        "scope_audit": static_scope_audit(),
        "integration_assessment": integration_assessment(),
        "source_ablation": {
            "source_function": "_e208_dense1024_leaf_eigh",
            "removed_block": NEWTON_BLOCK,
            "compiled_variant_name": E507_SKIP.__name__,
            "shared_function_monkeypatched": False,
            "route_function_monkeypatched_temporarily": True,
        },
    }
    if args.phase == "performance":
        if not RESULT_PATH.exists():
            raise RuntimeError(f"missing correctness result {RESULT_PATH}")
        prior = json.loads(RESULT_PATH.read_text())
        if prior.get("submission_sha256") != result["submission_sha256"]:
            raise RuntimeError("submission.py changed since correctness validation")
        result = prior
        result["device_performance"] = device_record()
        result["queue_performance"] = queue
    if args.phase in ("correctness", "all"):
        run_correctness(result)
    if args.phase in ("performance", "all"):
        run_performance(result, args.pairs)
    print(json.dumps({
        "result_path": str(RESULT_PATH),
        "decision": result.get("decision"),
        "correctness_passed": result.get("correctness", {}).get("passed"),
        "performance": result.get("performance", {}),
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
