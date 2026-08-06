"""E977: current-stack broad gate for deleting child CQR192 checkpoint zero."""

from __future__ import annotations

import contextlib
import functools
import hashlib
import json
from pathlib import Path
import statistics

import torch

import submission as sub
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
EXPECTED_HASH = "bad6f6e3da4ff4d71bbcea4aaf3063f695f78b45429f917bfb1194ecec34e1d4"
OUTPUT = ROOT / "results/e977_nearrank_skip_first_cqr_bad6f6e3.json"
ORIGINAL = sub._rankdef_cqr192


def source_hash():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


@contextlib.contextmanager
def patched(candidate):
    state = {"call": 0, "records": []}
    @functools.wraps(ORIGINAL)
    def cqr(value, *args, **kwargs):
        index = state["call"]
        state["call"] += 1
        skip = candidate and index == 0
        state["records"].append({"call": index, "shape": list(value.shape), "skipped": skip})
        return sub.normalize_columns_(value) if skip else ORIGINAL(value, *args, **kwargs)
    sub._rankdef_cqr192 = cqr
    try:
        yield state
    finally:
        sub._rankdef_cqr192 = ORIGINAL


def matrix_for(rotation=None):
    declared = 770005 if rotation is None else _combine(770005, rotation)
    return generate_input(60, 1024, 0, benchmark_input_seed(declared), "nearrank")


@torch.no_grad()
def parent(matrix, candidate, trace=False):
    fallbacks = []
    original_eigh = torch.linalg.eigh
    def traced(value, *args, **kwargs):
        if value.ndim == 3 and value.shape[-2:] == (1024, 1024):
            fallbacks.append(list(value.shape))
        return original_eigh(value, *args, **kwargs)
    with patched(candidate) as state:
        if trace:
            torch.linalg.eigh = traced
        try:
            output = sub.custom_kernel(matrix)
            torch.cuda.synchronize()
        finally:
            torch.linalg.eigh = original_eigh
    return output, fallbacks, state["records"]


def elapsed(matrix, candidate):
    clear_l2_cache()
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    begin.record(); output, _, _ = parent(matrix, candidate); end.record(); end.synchronize()
    value = float(begin.elapsed_time(end)); del output
    return value


def main():
    observed = source_hash()
    if observed != EXPECTED_HASH:
        raise RuntimeError(f"source drift: {observed}")
    rotations = (None, 17, 5907, 99173, 20260703, 0, 1, 2, 3, 7, 15, 42, 123, 1729, 8675309, 271828, 314159)
    rows = []
    actual = None
    for rotation in rotations:
        matrix = matrix_for(rotation)
        if rotation is None:
            actual = matrix
        baseline, base_fallbacks, base_calls = parent(matrix, False, trace=True)
        output, fallbacks, calls = parent(matrix, True, trace=True)
        row = {
            "rotation": rotation,
            "base_checker": list(check_implementation(matrix, baseline)),
            "checker": list(check_implementation(matrix, output)),
            "base_fallbacks": base_fallbacks,
            "candidate_fallbacks": fallbacks,
            "fallback_parity": base_fallbacks == fallbacks,
            "base_calls": base_calls,
            "candidate_calls": calls,
        }
        rows.append(row)
        print(rotation, row["checker"], base_fallbacks, fallbacks, flush=True)
        if not row["base_checker"][0] or not row["checker"][0] or not row["fallback_parity"] or len(calls) != 6:
            break
    timing = None
    if len(rows) == len(rotations):
        parent(actual, False); parent(actual, True); parent(actual, True); parent(actual, False)
        base_samples, new_samples, savings = [], [], []
        for index in range(32):
            order = (False, True) if not index & 1 else (True, False)
            sample = {candidate: elapsed(actual, candidate) for candidate in order}
            base_samples.append(sample[False]); new_samples.append(sample[True])
            savings.append(sample[False] - sample[True])
        timing = {
            "base_median_ms": statistics.median(base_samples),
            "candidate_median_ms": statistics.median(new_samples),
            "paired_saving_median_ms": statistics.median(savings),
            "wins": sum(value > 0 for value in savings),
            "pairs": len(savings),
            "base_samples_ms": base_samples,
            "candidate_samples_ms": new_samples,
            "paired_savings_ms": savings,
        }
    result = {
        "experiment": "E977 nearrank skip first child CQR192",
        "submission_sha256": observed,
        "cases": rows,
        "timing": timing,
        "decision": "PROMOTE" if timing and timing["paired_saving_median_ms"] >= 0.40 and timing["wins"] >= 24 else "NO_GO",
        "submission_sha256_at_finish": source_hash(),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
