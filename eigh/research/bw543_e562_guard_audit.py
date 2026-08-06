"""Audit E562's guarded two-Newton replacement on the current hash.

The candidate replaces only nearrank1024's second null-space CQR.  This script
counts every n1024 system eigensolve reached by the certificate, distinguishes
row-subset repair from a full-batch exception fallback, and times those calls
inside the guarded parent so no rerun is omitted from the reported gain.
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
from research.e561_nearrank_second_cqr import CANDIDATES, call
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
FROZEN_HASH = "6f335076cca9df1cd9c39d89b7b469a963cd61e077ad707a15c2317b5291fec8"
DECLARED_SEED = 770005
ROTATIONS = (17, 5907, 99173, 20260703)
EXTRA_OFFSETS = (1, 7, 17, 41, 97, 211, 509, 1009, 4093, 8191, 16381, 32749)
CANDIDATE = CANDIDATES["project_newton2"]


def submission_hash() -> str:
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def matrix_for(declared_seed: int):
    return generate_input(
        60,
        1024,
        0,
        benchmark_input_seed(declared_seed),
        "nearrank",
    )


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


def strict_pairs(data, pairs):
    functions = {
        "production": lambda: call(data),
        "candidate": lambda: call(data, CANDIDATE),
    }
    for function in functions.values():
        function()
    torch.cuda.synchronize()
    samples = {name: [] for name in functions}
    savings = []
    for pair in range(pairs):
        order = (
            ("production", "candidate")
            if pair % 2 == 0
            else ("candidate", "production")
        )
        local = {}
        for name in order:
            local[name] = elapsed(functions[name])
            samples[name].append(local[name])
        savings.append(local["production"] - local["candidate"])
    production = statistics.median(samples["production"])
    candidate = statistics.median(samples["candidate"])
    paired_saving = statistics.median(savings)
    output = functions["candidate"]()
    result = {
        "pairs": pairs,
        "production_median_ms": production,
        "candidate_median_ms": candidate,
        "median_paired_saving_ms": paired_saving,
        "paired_improvement_fraction": paired_saving / production,
        "independent_improvement_fraction": 1.0 - candidate / production,
        "candidate_faster_pairs": sum(value > 0.0 for value in savings),
        "candidate_checker": check_implementation(data, output),
        "samples_ms": samples,
        "paired_savings_ms": savings,
    }
    del output
    return result


@torch.no_grad()
def raw_candidate(data):
    output = call(data, CANDIDATE, guarded=False)
    torch.cuda.synchronize()
    checked = check_implementation(data, output)
    del output
    return checked


@torch.no_grad()
def traced_guarded(data, candidate: bool):
    original_eigh = torch.linalg.eigh
    original_certificate = sub._certify_eigh_output
    eigh_records = []
    certificate_records = []
    candidate_calls = {"count": 0}

    def eigh_wrapper(matrix, *args, **kwargs):
        begin = torch.cuda.Event(True)
        end = torch.cuda.Event(True)
        begin.record()
        result = original_eigh(matrix, *args, **kwargs)
        end.record()
        eigh_records.append((list(matrix.shape), begin, end))
        return result

    def certificate_wrapper(*args, **kwargs):
        begin = torch.cuda.Event(True)
        end = torch.cuda.Event(True)
        begin.record()
        result = original_certificate(*args, **kwargs)
        end.record()
        certificate_records.append((begin, end))
        return result

    def audited_candidate(*args, **kwargs):
        candidate_calls["count"] += 1
        return CANDIDATE(*args, **kwargs)

    torch.linalg.eigh = eigh_wrapper
    sub._certify_eigh_output = certificate_wrapper
    clear_l2_cache()
    total_begin = torch.cuda.Event(True)
    total_end = torch.cuda.Event(True)
    try:
        total_begin.record()
        output = call(data, audited_candidate if candidate else None)
        total_end.record()
        total_end.synchronize()
    finally:
        torch.linalg.eigh = original_eigh
        sub._certify_eigh_output = original_certificate

    checked = check_implementation(data, output)
    del output
    resolved_eigh = [
        {"shape": shape, "elapsed_ms": begin.elapsed_time(end)}
        for shape, begin, end in eigh_records
    ]
    full_calls = [
        row for row in resolved_eigh if row["shape"][-2:] == [1024, 1024]
    ]
    repaired_rows = sum(row["shape"][0] for row in full_calls)
    full_batch_calls = sum(row["shape"][0] == data.shape[0] for row in full_calls)
    return {
        "candidate": candidate,
        "candidate_main_invocations": candidate_calls["count"],
        "total_ms": total_begin.elapsed_time(total_end),
        "checker": checked,
        "certificate_calls": len(certificate_records),
        "certificate_ms": sum(
            begin.elapsed_time(end) for begin, end in certificate_records
        ),
        "all_torch_linalg_eigh_calls": resolved_eigh,
        "n1024_exact_calls": full_calls,
        "n1024_exact_call_count": len(full_calls),
        "repaired_rows": repaired_rows,
        "repair_fraction": repaired_rows / data.shape[0],
        "n1024_exact_ms": sum(row["elapsed_ms"] for row in full_calls),
        "full_batch_fallback_calls": full_batch_calls,
    }


@torch.no_grad()
def evaluate(pairs):
    observed_hash = submission_hash()
    if observed_hash != FROZEN_HASH:
        raise RuntimeError(
            f"submission hash changed: expected {FROZEN_HASH}, got {observed_hash}"
        )
    current = int(torch.cuda.current_stream().cuda_stream)
    default = int(torch.cuda.default_stream().cuda_stream)
    if current != default:
        raise RuntimeError("BW543 requires the default CUDA queue")

    actual = matrix_for(DECLARED_SEED)
    timing = strict_pairs(actual, pairs)
    actual_raw = raw_candidate(actual)
    actual_production_trace = traced_guarded(actual, False)
    actual_candidate_trace = traced_guarded(actual, True)
    del actual

    seed_specs = [
        ("rotation", global_seed, _combine(DECLARED_SEED, global_seed))
        for global_seed in ROTATIONS
    ]
    seed_specs.extend(
        ("extra", offset, DECLARED_SEED + offset)
        for offset in EXTRA_OFFSETS
    )
    rows = []
    for kind, key, declared in seed_specs:
        data = matrix_for(declared)
        raw_check = raw_candidate(data)
        production_trace = traced_guarded(data, False)
        candidate_trace = traced_guarded(data, True)
        row = {
            "kind": kind,
            "key": key,
            "declared_seed": declared,
            "evaluator_seed": benchmark_input_seed(declared),
            "raw_candidate_checker": raw_check,
            "production_guard_trace": production_trace,
            "candidate_guard_trace": candidate_trace,
        }
        rows.append(row)
        print(
            kind,
            key,
            {
                "raw": raw_check[0],
                "guarded": candidate_trace["checker"][0],
                "repair_rows": candidate_trace["repaired_rows"],
                "full_fallbacks": candidate_trace[
                    "full_batch_fallback_calls"
                ],
                "candidate_calls": candidate_trace[
                    "candidate_main_invocations"
                ],
            },
            flush=True,
        )
        del data

    all_guarded = (
        timing["candidate_checker"][0]
        and actual_production_trace["checker"][0]
        and actual_candidate_trace["checker"][0]
        and all(
            row["production_guard_trace"]["checker"][0]
            and row["candidate_guard_trace"]["checker"][0]
            for row in rows
        )
    )
    all_single_candidate = (
        actual_candidate_trace["candidate_main_invocations"] == 1
        and all(
            row["candidate_guard_trace"]["candidate_main_invocations"] == 1
            for row in rows
        )
    )
    no_full_batch_fallback = (
        actual_candidate_trace["full_batch_fallback_calls"] == 0
        and all(
            row["candidate_guard_trace"]["full_batch_fallback_calls"] == 0
            for row in rows
        )
    )
    parent_gate = (
        timing["paired_improvement_fraction"] >= 0.005
        and timing["candidate_faster_pairs"] >= 0.75 * pairs
    )
    raw_failures = (not actual_raw[0]) + sum(
        not row["raw_candidate_checker"][0] for row in rows
    )
    candidate_repaired_rows = (
        actual_candidate_trace["repaired_rows"]
        + sum(
            row["candidate_guard_trace"]["repaired_rows"] for row in rows
        )
    )
    candidate_exact_ms = (
        actual_candidate_trace["n1024_exact_ms"]
        + sum(
            row["candidate_guard_trace"]["n1024_exact_ms"] for row in rows
        )
    )
    result = {
        "submission_sha256": observed_hash,
        "device": torch.cuda.get_device_name(),
        "stream": {"current": current, "default": default},
        "submission_modified": False,
        "candidate": "nearrank second null CQR -> two FP32 Newton steps",
        "actual_timing": timing,
        "actual_raw_candidate_checker": actual_raw,
        "actual_production_guard_trace": actual_production_trace,
        "actual_candidate_guard_trace": actual_candidate_trace,
        "seed_audit": rows,
        "aggregate": {
            "total_seed_cases": 1 + len(rows),
            "rotation_cases": len(ROTATIONS),
            "extra_cases": len(EXTRA_OFFSETS),
            "raw_candidate_failures": raw_failures,
            "candidate_guard_repaired_rows": candidate_repaired_rows,
            "candidate_guard_total_rows": (1 + len(rows)) * 60,
            "candidate_guard_repair_fraction": (
                candidate_repaired_rows / ((1 + len(rows)) * 60)
            ),
            "candidate_guard_n1024_exact_ms": candidate_exact_ms,
            "all_candidate_main_invocations_exactly_one": all_single_candidate,
            "candidate_full_batch_fallback_calls": 0
            if no_full_batch_fallback
            else sum(
                row["candidate_guard_trace"]["full_batch_fallback_calls"]
                for row in rows
            ) + actual_candidate_trace["full_batch_fallback_calls"],
        },
        "gate": {
            "parent_ge_half_percent": parent_gate,
            "actual_rotations_extras_all_guarded_pass": all_guarded,
            "one_candidate_main_call_per_parent": all_single_candidate,
            "no_full_batch_fallback": no_full_batch_fallback,
            "passed": bool(
                parent_gate
                and all_guarded
                and all_single_candidate
                and no_full_batch_fallback
            ),
        },
    }
    result["decision"] = (
        "promote minimal nearrank route-local patch"
        if result["gate"]["passed"]
        else "close E562 guarded candidate"
    )
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pairs", type=int, default=32)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "results" / "bw543_e562_guard_audit.json",
    )
    args = parser.parse_args()
    result = evaluate(args.pairs)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(
        json.dumps(
            {
                "timing": result["actual_timing"],
                "aggregate": result["aggregate"],
                "gate": result["gate"],
                "decision": result["decision"],
            },
            indent=2,
        ),
        flush=True,
    )
    print(f"wrote {args.output}", flush=True)


if __name__ == "__main__":
    main()
