"""Trace and parent-gate BW537 active256 completion on mixed512.

Research/results only.  The active256 monkeypatch is reused byte-for-byte;
this script does not pool or alter any first-CQR checkpoint.
"""

from __future__ import annotations

from contextlib import contextmanager
import argparse
import hashlib
import json
from pathlib import Path
import statistics

import torch

import submission as sub
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
import research.bw537_lapack_active256_t64 as bw537
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
FROZEN_HASH = "55c90e01631c9d5ddc9fc08efe2d3986c323768b36d1131fd12e9d5207c58c1d"
DECLARED_SEED = 770001
ROTATIONS = (17, 5907, 99173, 20260703)
ORIGINAL_QR = sub.mixed_qr_active
ORIGINAL_PSD_PRE = sub._e484_mixed_psd_rowscale_pre


def submission_hash() -> str:
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def matrix_for(declared_seed: int) -> torch.Tensor:
    return generate_input(
        640,
        512,
        2,
        benchmark_input_seed(declared_seed),
        "mixed",
    )


@contextmanager
def candidate_patch():
    sub.mixed_qr_active = bw537.active256_t64
    try:
        yield
    finally:
        sub.mixed_qr_active = ORIGINAL_QR


def parent(data: torch.Tensor, candidate: bool):
    if not candidate:
        return sub.custom_kernel(data)
    with candidate_patch():
        return sub.custom_kernel(data)


@torch.no_grad()
def trace_and_capture(data: torch.Tensor):
    calls = []
    captured = []
    group_calls = []
    context = []

    def psd_pre(psd, rowscale, *, qr_module=None):
        group_calls.append(
            {
                "psd_shape": list(psd.shape),
                "rowscale_shape": list(rowscale.shape),
            }
        )
        context.append("_e484_mixed_psd_rowscale_pre")
        try:
            return ORIGINAL_PSD_PRE(psd, rowscale, qr_module=qr_module)
        finally:
            context.pop()

    def qr(matrix, *, complete, module=None):
        row = {
            "shape": list(matrix.shape),
            "complete": bool(complete),
            "module_is_none": module is None,
            "owner": context[-1] if context else "other",
        }
        calls.append(row)
        if matrix.shape[1:] == (512, 256) and complete:
            captured.append(matrix.detach().clone())
        return ORIGINAL_QR(matrix, complete=complete, module=module)

    sub._e484_mixed_psd_rowscale_pre = psd_pre
    sub.mixed_qr_active = qr
    try:
        output = sub.custom_kernel(data)
    finally:
        sub.mixed_qr_active = ORIGINAL_QR
        sub._e484_mixed_psd_rowscale_pre = ORIGINAL_PSD_PRE
    torch.cuda.synchronize()
    checked = check_implementation(data, output)
    del output
    return {
        "mixed_qr_calls": calls,
        "psd_rowscale_group_calls": group_calls,
        "active256_call_count": len(captured),
        "active256_batches": [int(matrix.shape[0]) for matrix in captured],
        "production_checker": checked,
    }, captured


def timed(function):
    clear_l2_cache()
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    begin.record()
    output = function()
    end.record()
    end.synchronize()
    elapsed = begin.elapsed_time(end)
    del output
    return elapsed


def strict_pairs(production, candidate, pairs: int):
    for function in (production, candidate, candidate, production):
        output = function()
        del output
    torch.cuda.synchronize()
    samples = {"production": [], "candidate": []}
    savings = []
    for pair in range(pairs):
        order = (
            (("production", production), ("candidate", candidate))
            if pair % 2 == 0
            else (("candidate", candidate), ("production", production))
        )
        local = {}
        for name, function in order:
            value = timed(function)
            samples[name].append(value)
            local[name] = value
        savings.append(local["production"] - local["candidate"])
    production_median = statistics.median(samples["production"])
    candidate_median = statistics.median(samples["candidate"])
    return {
        "pairs": pairs,
        "production_median_ms": production_median,
        "candidate_median_ms": candidate_median,
        "median_paired_saving_ms": statistics.median(savings),
        "paired_improvement_fraction": (
            statistics.median(savings) / production_median
        ),
        "improvement_fraction": 1.0 - candidate_median / production_median,
        "candidate_faster_pairs": sum(value > 0.0 for value in savings),
        "paired_savings_ms": savings,
        "samples_ms": samples,
    }


def stage_call(captured, candidate: bool):
    outputs = []
    for matrix in captured:
        outputs.append(
            bw537.active256_t64(matrix, complete=True, module=None)
            if candidate
            else ORIGINAL_QR(matrix, complete=True, module=None)
        )
    return outputs


@torch.no_grad()
def stage_equivalence(captured):
    rows = []
    for matrix in captured:
        production = ORIGINAL_QR(matrix, complete=True, module=None)
        candidate = bw537.active256_t64(
            matrix, complete=True, module=None
        )
        rows.append(
            {
                "shape": list(matrix.shape),
                "max_abs_difference": float(
                    (candidate - production).abs().amax().item()
                ),
                "candidate_orthogonality_max": float(
                    (
                        candidate.mT @ candidate
                        - torch.eye(512, device=candidate.device)
                    )
                    .abs()
                    .amax()
                    .item()
                ),
            }
        )
    return rows


@torch.no_grad()
def parent_checks(data):
    production = parent(data, False)
    candidate = parent(data, True)
    torch.cuda.synchronize()
    result = {
        "production": check_implementation(data, production),
        "candidate": check_implementation(data, candidate),
        "vectors_max_abs_difference": float(
            (production[0] - candidate[0]).abs().amax().item()
        ),
        "values_max_abs_difference": float(
            (production[1] - candidate[1]).abs().amax().item()
        ),
    }
    del production, candidate
    return result


@torch.no_grad()
def evaluate(actual_pairs: int, rotation_pairs: int):
    observed_hash = submission_hash()
    if observed_hash != FROZEN_HASH:
        raise RuntimeError(
            f"submission hash changed: expected {FROZEN_HASH}, got {observed_hash}"
        )
    current = int(torch.cuda.current_stream().cuda_stream)
    default = int(torch.cuda.default_stream().cuda_stream)
    if current != default:
        raise RuntimeError("BW538 requires the default CUDA stream")

    cases = [("actual", DECLARED_SEED, None)]
    cases.extend(
        (
            f"rotation_{global_seed}",
            _combine(DECLARED_SEED, global_seed),
            global_seed,
        )
        for global_seed in ROTATIONS
    )
    rows = {}
    for label, declared_seed, global_seed in cases:
        data = matrix_for(declared_seed)
        trace, captured = trace_and_capture(data)
        pairs = actual_pairs if global_seed is None else rotation_pairs
        isolated = (
            strict_pairs(
                lambda: stage_call(captured, False),
                lambda: stage_call(captured, True),
                pairs,
            )
            if captured
            else None
        )
        checks = parent_checks(data)
        parent_timing = strict_pairs(
            lambda: parent(data, False),
            lambda: parent(data, True),
            pairs,
        )
        rows[label] = {
            "global_seed": global_seed,
            "declared_seed": int(declared_seed),
            "evaluator_seed": benchmark_input_seed(declared_seed),
            "trace": trace,
            "isolated_equivalence": stage_equivalence(captured),
            "isolated_timing": isolated,
            "parent_checks": checks,
            "parent_timing": parent_timing,
        }
        print(
            label,
            {
                "active256_batches": trace["active256_batches"],
                "parent_improvement": parent_timing["improvement_fraction"],
                "parent_paired_saving": parent_timing[
                    "median_paired_saving_ms"
                ],
                "wins": parent_timing["candidate_faster_pairs"],
                "pairs": pairs,
                "candidate_checker": checks["candidate"][0],
            },
            flush=True,
        )
        del captured, data

    all_checks = all(
        row["trace"]["production_checker"][0]
        and row["parent_checks"]["production"][0]
        and row["parent_checks"]["candidate"][0]
        for row in rows.values()
    )
    all_reached = all(
        row["trace"]["active256_call_count"] > 0 for row in rows.values()
    )
    all_half_percent = all(
        row["parent_timing"]["paired_improvement_fraction"] >= 0.005
        for row in rows.values()
    )
    all_positive_paired = all(
        row["parent_timing"]["median_paired_saving_ms"] > 0.0
        and row["parent_timing"]["candidate_faster_pairs"]
        >= 0.75 * row["parent_timing"]["pairs"]
        for row in rows.values()
    )
    promote = (
        all_checks and all_reached and all_half_percent and all_positive_paired
    )
    return {
        "submission_sha256": observed_hash,
        "device": torch.cuda.get_device_name(),
        "stream": {"current": current, "default": default},
        "candidate": "reuse BW537 compact active256 + warp-owned T64",
        "first_cqr_pooling_touched": False,
        "cases": rows,
        "gate": {
            "all_official_checks_passed": all_checks,
            "all_cases_reached_active256": all_reached,
            "all_cases_parent_ge_half_percent": all_half_percent,
            "all_cases_positive_paired_and_ge_75pct_wins": all_positive_paired,
            "passed": promote,
        },
        "decision": (
            "propose generic or explicit mixed active256 promotion"
            if promote
            else "only LAPACK route currently justifies active256 promotion"
        ),
        "submission_modified": False,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--actual-pairs", type=int, default=40)
    parser.add_argument("--rotation-pairs", type=int, default=12)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "results" / "bw538_mixed512_active256_t64.json",
    )
    args = parser.parse_args()
    result = evaluate(args.actual_pairs, args.rotation_pairs)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"gate": result["gate"], "decision": result["decision"]}, indent=2))
    print(f"wrote {args.output}", flush=True)


if __name__ == "__main__":
    main()
