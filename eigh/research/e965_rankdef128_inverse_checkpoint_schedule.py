"""E965: schedule FP32 inverse-GEMM only at non-authoritative rankdef CQRs."""

from __future__ import annotations

import contextlib
import hashlib
import json
from pathlib import Path
import statistics

import torch

import submission as sub
from reference import check_implementation
from research import e964_rankdef128_inverse_fp32_gemm as inverse_impl
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
EXPECTED_HASH = "bad6f6e3da4ff4d71bbcea4aaf3063f695f78b45429f917bfb1194ecec34e1d4"
OUTPUT = ROOT / "results/e965_rankdef128_inverse_checkpoint_bad6f6e3.json"
ORIGINAL = sub._rankdef_cqr128


def source_hash():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


@contextlib.contextmanager
def patched(schedule: tuple[int, ...]):
    state = {"call": 0}
    def scheduled(matrix, *, ridge, gram_precision):
        index = state["call"]
        state["call"] += 1
        function = inverse_impl.candidate if index in schedule else ORIGINAL
        return function(matrix, ridge=ridge, gram_precision=gram_precision)
    sub._rankdef_cqr128 = scheduled
    try:
        yield state
    finally:
        sub._rankdef_cqr128 = ORIGINAL


@torch.no_grad()
def parent(matrix, schedule, trace=False):
    calls = []
    original_eigh = torch.linalg.eigh
    def traced(value, *args, **kwargs):
        if value.ndim == 3 and value.shape[-2:] == (512, 512):
            calls.append(list(value.shape))
        return original_eigh(value, *args, **kwargs)
    with patched(schedule) as state:
        if trace:
            torch.linalg.eigh = traced
        try:
            output = sub.custom_kernel(matrix)
            torch.cuda.synchronize()
        finally:
            torch.linalg.eigh = original_eigh
    return output, calls, state["call"]


def elapsed(matrix, schedule):
    clear_l2_cache()
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    begin.record(); output, _, _ = parent(matrix, schedule); end.record(); end.synchronize()
    value = float(begin.elapsed_time(end)); del output
    return value


@torch.no_grad()
def main():
    observed = source_hash()
    if observed != EXPECTED_HASH:
        raise RuntimeError(f"source drift: {observed}")
    matrix = inverse_impl.matrix_for()
    schedules = {
        "base": (),
        "first": (0,),
        "second": (1,),
        "first_second": (0, 1),
        "third": (2,),
        "second_third": (1, 2),
        "all": (0, 1, 2),
    }
    rows = {}
    for name, schedule in schedules.items():
        output, fallbacks, calls = parent(matrix, schedule, trace=True)
        checker = list(check_implementation(matrix, output))
        elapsed(matrix, schedule)
        samples = [elapsed(matrix, schedule) for _ in range(9)]
        rows[name] = {
            "schedule": schedule,
            "checker": checker,
            "full512_fallbacks": fallbacks,
            "cqr128_calls": calls,
            "median_ms": statistics.median(samples),
            "samples_ms": samples,
        }
        print(name, rows[name], flush=True)
    eligible = [
        name for name, row in rows.items()
        if name != "base" and row["checker"][0] and not row["full512_fallbacks"]
    ]
    best = min(eligible, key=lambda name: rows[name]["median_ms"]) if eligible else None
    paired = None
    if best is not None:
        base_samples, new_samples, savings = [], [], []
        for index in range(28):
            order = ("base", best) if not index & 1 else (best, "base")
            sample = {name: elapsed(matrix, schedules[name]) for name in order}
            base_samples.append(sample["base"]); new_samples.append(sample[best])
            savings.append(sample["base"] - sample[best])
        paired = {
            "candidate": best,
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
        "experiment": "E965 rankdef n128 inverse checkpoint schedule",
        "submission_sha256": observed,
        "screen": rows,
        "selected": best,
        "paired": paired,
        "decision": "CONTINUE_ROTATIONS" if paired and paired["paired_saving_median_ms"] >= 0.30 and paired["wins"] >= 21 else "NO_GO",
        "submission_sha256_at_finish": source_hash(),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
