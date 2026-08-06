"""E1364: compare the old packed n170 factor against current CQR170."""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import statistics
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.e334_cqr170_cuda import cqr as packed_cqr170
from utils import clear_l2_cache


EXPECTED = "cb3df8cfff4b5ce65add5646cc8f5a4f421fe0dbdf3e0630574a9b2e09b17aff"
OUTPUT = ROOT / "results/e1364_cqr170_packed_factor_ab.json"
ORIGINAL = sub.cholesky_orthonormalize


def elapsed(function):
    clear_l2_cache()
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    begin.record(); output = function(); end.record(); end.synchronize()
    value = float(begin.elapsed_time(end)); del output
    return value


def paired(base, candidate, pairs=24):
    base(); candidate(); torch.cuda.synchronize()
    rows = []
    for index in range(pairs):
        order = (("base", base), ("candidate", candidate))
        if index & 1:
            order = order[::-1]
        rows.append({name: elapsed(function) for name, function in order})
    savings = [row["base"] - row["candidate"] for row in rows]
    return {
        "base_median_ms": statistics.median(row["base"] for row in rows),
        "candidate_median_ms": statistics.median(row["candidate"] for row in rows),
        "paired_saving_median_ms": statistics.median(savings),
        "wins": sum(value > 0 for value in savings),
        "pairs": pairs,
        "savings_ms": savings,
    }


def capture(data):
    calls = []
    def wrapper(matrix, **kwargs):
        if matrix.shape[-1] == 170:
            calls.append((matrix.detach().clone(), dict(kwargs)))
        return ORIGINAL(matrix, **kwargs)
    sub.cholesky_orthonormalize = wrapper
    try:
        output = sub.custom_kernel(data)
    finally:
        sub.cholesky_orthonormalize = ORIGINAL
    if len(calls) != 1:
        raise RuntimeError(f"rank170 calls: {len(calls)}")
    return output, calls[0]


@contextmanager
def patched(enabled):
    def wrapper(matrix, **kwargs):
        return packed_cqr170(matrix) if matrix.shape[-1] == 170 else ORIGINAL(matrix, **kwargs)
    sub.cholesky_orthonormalize = wrapper if enabled else ORIGINAL
    try:
        yield
    finally:
        sub.cholesky_orthonormalize = ORIGINAL


def parent(data, enabled):
    with patched(enabled):
        return sub.custom_kernel(data)


@torch.no_grad()
def main():
    digest = hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()
    if digest != EXPECTED:
        raise RuntimeError(digest)
    cases = {
        "clustered": generate_input(640, 512, 0, benchmark_input_seed(770004), "clustered"),
        "mixed": generate_input(640, 512, 2, benchmark_input_seed(770001), "mixed"),
    }
    result = {"experiment": "E1364 packed n170 POTRF A/B", "submission_sha256": digest, "cases": {}}
    for name, data in cases.items():
        baseline, (matrix, kwargs) = capture(data)
        base_stage = lambda m=matrix, k=kwargs: ORIGINAL(m, **k)
        trial_stage = lambda m=matrix: packed_cqr170(m)
        q0, q1 = base_stage(), trial_stage()
        stage = paired(base_stage, trial_stage)
        trial = parent(data, True)
        checker = list(check_implementation(data, trial))
        parent_timing = paired(
            lambda d=data: parent(d, False),
            lambda d=data: parent(d, True),
            24,
        ) if checker[0] else None
        result["cases"][name] = {
            "matrix_shape": list(matrix.shape),
            "kwargs": kwargs,
            "baseline_checker": list(check_implementation(data, baseline)),
            "max_abs_difference": float((q0 - q1).abs().amax()),
            "stage": stage,
            "checker": checker,
            "parent": parent_timing,
        }
        del q0, q1, trial
    clustered = result["cases"]["clustered"]
    mixed = result["cases"]["mixed"]
    result["decision"] = (
        "CONTINUE_ROTATIONS"
        if clustered["checker"][0] and mixed["checker"][0]
        and clustered["parent"]["paired_saving_median_ms"] >= 0.10
        and mixed["parent"]["paired_saving_median_ms"] >= -0.03
        else "NO_GO"
    )
    result["submission_sha256_at_finish"] = hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
