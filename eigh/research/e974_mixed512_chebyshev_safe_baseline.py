"""E974: full gate for E970 degree32 with production refinement schedule."""

from __future__ import annotations

import contextlib
import hashlib
import json
from pathlib import Path
import statistics

import torch

import submission as sub
from reference import check_implementation
from research.e970_mixed512_fused_chebyshev_null import CANDIDATES, ORIGINAL
from research.e972_mixed512_chebyshev_rotation_gate import matrix_for
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
EXPECTED_HASH = "bad6f6e3da4ff4d71bbcea4aaf3063f695f78b45429f917bfb1194ecec34e1d4"
OUTPUT = ROOT / "results/e974_mixed512_chebyshev_safe_bad6f6e3.json"


def source_hash():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


@contextlib.contextmanager
def patched(candidate):
    sub._e212_mixed_lowrank512 = CANDIDATES[5] if candidate else ORIGINAL
    try:
        yield
    finally:
        sub._e212_mixed_lowrank512 = ORIGINAL


@torch.no_grad()
def parent(matrix, candidate, trace=False):
    calls = []
    original_eigh = torch.linalg.eigh
    def traced(value, *args, **kwargs):
        if value.ndim == 3 and value.shape[-2:] == (512, 512):
            calls.append(list(value.shape))
        return original_eigh(value, *args, **kwargs)
    with patched(candidate):
        if trace:
            torch.linalg.eigh = traced
        try:
            output = sub.custom_kernel(matrix)
            torch.cuda.synchronize()
        finally:
            torch.linalg.eigh = original_eigh
    return output, calls


def elapsed(matrix, candidate):
    clear_l2_cache()
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    begin.record(); output, _ = parent(matrix, candidate); end.record(); end.synchronize()
    value = float(begin.elapsed_time(end)); del output
    return value


def main():
    observed = source_hash()
    if observed != EXPECTED_HASH:
        raise RuntimeError(f"source drift: {observed}")
    rows = []
    rotations = (None, 17, 5907, 99173, 20260703, 0, 1, 2, 3, 7, 15, 42, 123, 1729, 8675309)
    actual = None
    for rotation in rotations:
        matrix = matrix_for(rotation)
        if rotation is None:
            actual = matrix
        baseline, base_fallbacks = parent(matrix, False, trace=True)
        output, fallbacks = parent(matrix, True, trace=True)
        row = {
            "rotation": rotation,
            "base_checker": list(check_implementation(matrix, baseline)),
            "checker": list(check_implementation(matrix, output)),
            "base_full512_fallbacks": base_fallbacks,
            "candidate_full512_fallbacks": fallbacks,
            "no_added_fallback": len(fallbacks) <= len(base_fallbacks),
        }
        rows.append(row)
        print(row, flush=True)
        if not row["base_checker"][0] or not row["checker"][0] or not row["no_added_fallback"]:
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
        "experiment": "E974 safe degree32 Chebyshev lowrank filter",
        "submission_sha256": observed,
        "cases": rows,
        "timing": timing,
        "decision": "PROMOTE" if timing and timing["paired_saving_median_ms"] >= 0.12 and timing["wins"] >= 24 else "NO_GO",
        "submission_sha256_at_finish": source_hash(),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
