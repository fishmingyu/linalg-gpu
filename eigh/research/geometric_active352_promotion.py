"""Promotion-grade audit for the true active352 geometric completion."""

from __future__ import annotations

import hashlib
import inspect
import json
import os
import re
import statistics
from pathlib import Path

import torch

import submission as sub
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.geometric_active352_completion import (
    ACTIVE_GEOMETRIC,
    active352_completion,
    factor_leaf64,
    factor_leaf96,
    factor_pair160,
    left_source,
    right_source,
    T160_SOURCE,
    T64_WRAPPER,
)
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
# Parent-confirmed successor of b9a6cc.  Its only intervening production
# change is E503 dense2048 center_probe_iterations=5; geometric is unchanged.
EXPECTED_HASH = "26f0c0c0bfb48e494e33638cd7f776971fbf4fac9d507e4f38455c495b0ffceb"
DECLARED_SEED = 780007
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
    1618033,
    271828,
    20260704,
    42424242,
)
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
ORIGINAL = sub._lowrank_geometric352_eigh


def data_for(seed):
    return generate_input(
        60, 1024, 0, seed, "lapack_dense_geometric_spectrum"
    )


def parse_metrics(message):
    result = {}
    for key in METRIC_KEYS:
        match = re.search(rf"{key}=([0-9.eE+-]+)", message)
        if match:
            result[key] = float(match.group(1))
    return result


@torch.no_grad()
def baseline_checks(data):
    direct = ORIGINAL(data)
    parent = sub.custom_kernel(data)
    return {
        "direct": check_implementation(data, direct),
        "parent": check_implementation(data, parent),
    }


class Patch:
    def __enter__(self):
        self.original = sub._lowrank_geometric352_eigh
        sub._lowrank_geometric352_eigh = ACTIVE_GEOMETRIC
        return self

    def __exit__(self, exc_type, exc, traceback):
        sub._lowrank_geometric352_eigh = self.original


@torch.no_grad()
def candidate_checks(data):
    direct = ACTIVE_GEOMETRIC(data)
    with Patch():
        parent = sub.custom_kernel(data)
    direct_check = check_implementation(data, direct)
    parent_check = check_implementation(data, parent)
    return {
        "direct": direct_check,
        "parent": parent_check,
        "direct_metrics": parse_metrics(direct_check[1]),
        "parent_metrics": parse_metrics(parent_check[1]),
    }


@torch.no_grad()
def parent(data, candidate):
    if not candidate:
        return sub.custom_kernel(data)
    with Patch():
        return sub.custom_kernel(data)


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


def paired(baseline, candidate, pairs):
    for function in (baseline, candidate, candidate, baseline):
        output = function()
        del output
    torch.cuda.synchronize()
    samples = {"production": [], "active352": []}
    deltas = []
    for pair in range(pairs):
        order = (("production", baseline), ("active352", candidate))
        if pair & 1:
            order = tuple(reversed(order))
        local = {}
        for label, function in order:
            local[label] = elapsed(function)
            samples[label].append(local[label])
        deltas.append(local["active352"] - local["production"])
    production = statistics.median(samples["production"])
    active = statistics.median(samples["active352"])
    return {
        "pairs": pairs,
        "production_median_ms": production,
        "active352_median_ms": active,
        "improvement_fraction": 1.0 - active / production,
        "saving_ms": production - active,
        "paired_delta_median_ms": statistics.median(deltas),
        "active352_faster_pairs": sum(delta < 0 for delta in deltas),
        "delta_samples_ms": deltas,
        "samples_ms": samples,
        "cold_l2_each_call": True,
        "alternating_ab_ba": True,
    }


def update_worst(worst, label, checks):
    for kind in ("direct", "parent"):
        for key, value in checks[f"{kind}_metrics"].items():
            if value > worst[kind][key]["value"]:
                worst[kind][key] = {"value": value, "case": label}


def static_queue_audit():
    python_sources = {
        "active352_completion": inspect.getsource(active352_completion),
        "factor_pair160": inspect.getsource(factor_pair160),
        "factor_leaf96": inspect.getsource(factor_leaf96),
        "factor_leaf64": inspect.getsource(factor_leaf64),
    }
    cuda_sources = {
        "left_panel": left_source(),
        "right_panel": right_source(),
        "t64_wrapper": T64_WRAPPER,
        "t160": T160_SOURCE,
    }
    forbidden_python = (
        "torch.cuda.Stream",
        "torch.cuda.stream(",
        "torch.cuda.Event",
        "record_stream",
    )
    forbidden_cuda = (
        "cudaStreamCreate",
        "cudaEventCreate",
        "cudaLaunchHostFunc",
    )
    python_hits = {
        name: [token for token in forbidden_python if token in source]
        for name, source in python_sources.items()
    }
    cuda_hits = {
        name: [token for token in forbidden_cuda if token in source]
        for name, source in cuda_sources.items()
    }
    return {
        "python_forbidden_hits": python_hits,
        "cuda_forbidden_hits": cuda_hits,
        "all_clear": not any(python_hits.values()) and not any(cuda_hits.values()),
        "launch_contract": (
            "CUDAKernel.launch uses the caller's current queue; no candidate "
            "function creates, switches, or synchronizes a secondary queue"
        ),
    }


@torch.no_grad()
def main():
    submission_hash = hashlib.sha256(
        (ROOT / "submission.py").read_bytes()
    ).hexdigest()
    if submission_hash != EXPECTED_HASH:
        raise RuntimeError(f"unexpected submission hash {submission_hash}")
    current = int(torch.cuda.current_stream().cuda_stream)
    default = int(torch.cuda.default_stream().cuda_stream)
    if current != default:
        raise RuntimeError("promotion audit requires default CUDA queue")

    actual = data_for(benchmark_input_seed(DECLARED_SEED))
    actual_baseline = baseline_checks(actual)
    actual_candidate = candidate_checks(actual)
    timing = paired(
        lambda: parent(actual, False), lambda: parent(actual, True), 40
    )

    worst = {
        kind: {
            key: {"value": float("-inf"), "case": None}
            for key in METRIC_KEYS
        }
        for kind in ("direct", "parent")
    }
    update_worst(worst, "actual", actual_candidate)
    accepted = []
    exclusions = []
    for global_seed in ROTATION_POOL:
        if len(accepted) >= REQUIRED_ROTATIONS:
            break
        combined = _combine(DECLARED_SEED, global_seed)
        data = data_for(combined)
        baseline = baseline_checks(data)
        if not (baseline["direct"][0] and baseline["parent"][0]):
            exclusions.append(
                {
                    "global_seed": global_seed,
                    "combined_seed": combined,
                    "baseline": baseline,
                    "reason": "production baseline checker failure",
                }
            )
            print("baseline_exclusion", global_seed, baseline, flush=True)
            del data
            continue
        checks = candidate_checks(data)
        row = {
            "global_seed": global_seed,
            "combined_seed": combined,
            "baseline": baseline,
            "candidate": checks,
        }
        accepted.append(row)
        update_worst(worst, f"rotation_{global_seed}", checks)
        print(
            "rotation",
            global_seed,
            checks["direct"][0],
            checks["parent"][0],
            flush=True,
        )
        del data

    raw_data = data_for(99173)
    raw_baseline = baseline_checks(raw_data)
    raw_candidate = candidate_checks(raw_data)
    update_worst(worst, "raw99173", raw_candidate)
    del raw_data

    margins = {"direct": {}, "parent": {}}
    for kind in margins:
        for key, gate in GATES.items():
            value = worst[kind][key]["value"]
            margins[kind][key] = {
                "gate": gate,
                "worst": value,
                "remaining": gate - value,
                "fraction_used": value / gate,
                "case": worst[kind][key]["case"],
            }

    rotations_good = (
        len(accepted) >= REQUIRED_ROTATIONS
        and all(
            row["candidate"]["direct"][0]
            and row["candidate"]["parent"][0]
            for row in accepted
        )
    )
    actual_good = (
        actual_baseline["direct"][0]
        and actual_baseline["parent"][0]
        and actual_candidate["direct"][0]
        and actual_candidate["parent"][0]
    )
    raw_good = (
        raw_baseline["direct"][0]
        and raw_baseline["parent"][0]
        and raw_candidate["direct"][0]
        and raw_candidate["parent"][0]
    )
    timing_good = (
        timing["improvement_fraction"] >= 0.005
        and timing["paired_delta_median_ms"] < 0.0
        and timing["active352_faster_pairs"] >= 32
    )
    queue_audit = static_queue_audit()
    result = {
        "device": {
            "name": torch.cuda.get_device_name(),
            "logical_index": torch.cuda.current_device(),
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        },
        "stream": {"current": current, "default": default},
        "submission_sha256": submission_hash,
        "candidate": (
            "active352 fixed CUDA completion with V192/T192 then V160/T160"
        ),
        "actual": {
            "baseline": actual_baseline,
            "candidate": actual_candidate,
        },
        "promotion_parent_timing": timing,
        "correctness": {
            "required_rotations": REQUIRED_ROTATIONS,
            "accepted_rotations": accepted,
            "baseline_exclusions": exclusions,
            "raw99173": {
                "baseline": raw_baseline,
                "candidate": raw_candidate,
            },
            "worst_metrics": worst,
            "checker_gate_margins": margins,
        },
        "static_default_queue_audit": queue_audit,
        "minimal_integration_scope": {
            "kernel_assets": (
                "add cached left96/rows832 and right64/rows736 direct-parent "
                "NVRTC panels plus T64 and T160 assembly kernels"
            ),
            "helpers": (
                "add fixed factor_leaf96, factor_leaf64, factor_pair160, and "
                "active352_completion helpers; keep first _factor_pair unchanged"
            ),
            "route_edit": (
                "only _lowrank_geometric352_eigh: delete padded_rank384 seed "
                "allocation/copies and call active352_completion(basis.contiguous())"
            ),
            "unchanged": (
                "geometric CQR352, leaf eigensolver, merge, certificate, all "
                "other compact-WY consumers, and every non-geometric route"
            ),
        },
        "submission_modified": False,
    }
    result["decision"] = (
        "promotion audit passed; ready for route-local integration"
        if actual_good
        and rotations_good
        and raw_good
        and timing_good
        and queue_audit["all_clear"]
        else "promotion audit failed"
    )
    print("timing", timing, flush=True)
    print("margins", margins, flush=True)
    print("raw99173", raw_candidate, flush=True)
    print("queue", queue_audit, flush=True)
    print("decision", result["decision"], flush=True)
    path = ROOT / "results" / "geometric_active352_promotion.json"
    path.write_text(json.dumps(result, indent=2) + "\n")
    print(f"wrote {path}", flush=True)


if __name__ == "__main__":
    main()
