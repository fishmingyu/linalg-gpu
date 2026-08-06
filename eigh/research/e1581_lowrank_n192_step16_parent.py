"""E1581: decisive full-parent A/B for the E1580 16-step n192 solve."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import statistics

import torch

import submission as sub
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research import e1580_lowrank_n192_sturm_budget as trial
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = trial.EXPECTED
OUTPUT = ROOT / "results/e1581_lowrank_n192_step16_parent.json"
STEPS = 16


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def matrix(rotation=None):
    declared = 770001 if rotation is None else _combine(770001, rotation)
    return generate_input(640, 512, 2, benchmark_input_seed(declared), "mixed")


@torch.no_grad()
def parent(data, candidate):
    calls = []
    original = torch.linalg.eigh

    def traced(value, *args, **kwargs):
        calls.append(list(value.shape))
        return original(value, *args, **kwargs)

    torch.linalg.eigh = traced
    try:
        with trial.patched(STEPS if candidate else None):
            output = sub.custom_kernel(data)
        torch.cuda.synchronize()
    finally:
        torch.linalg.eigh = original
    return output, calls


def elapsed(function):
    clear_l2_cache()
    begin, end = torch.cuda.Event(True), torch.cuda.Event(True)
    begin.record()
    output = function()
    end.record()
    end.synchronize()
    value = float(begin.elapsed_time(end))
    del output
    return value


def paired(base, candidate, pairs):
    for function in (base, candidate, candidate, base):
        function()
    torch.cuda.synchronize()
    rows = []
    for index in range(pairs):
        order = (("production", base), ("candidate", candidate))
        if index & 1:
            order = order[::-1]
        rows.append({name: elapsed(function) for name, function in order})
    savings = [row["production"] - row["candidate"] for row in rows]
    return {
        "production_median_ms": statistics.median(row["production"] for row in rows),
        "candidate_median_ms": statistics.median(row["candidate"] for row in rows),
        "paired_saving_median_ms": statistics.median(savings),
        "wins": sum(value > 0 for value in savings),
        "pairs": pairs,
        "rows": rows,
    }


@torch.no_grad()
def main():
    if digest() != EXPECTED:
        raise RuntimeError(digest())
    data = matrix()
    base_output, base_calls = parent(data, False)
    output, calls = parent(data, True)
    checks = {
        "production": list(check_implementation(data, base_output)),
        "candidate": list(check_implementation(data, output)),
        "production_fallbacks": base_calls,
        "candidate_fallbacks": calls,
        "finite": bool(torch.isfinite(output[0]).all() and torch.isfinite(output[1]).all()),
    }
    timing = paired(lambda: parent(data, False)[0], lambda: parent(data, True)[0], 40)
    rotations = []
    if (
        checks["candidate"][0] and checks["finite"]
        and calls == base_calls
        and timing["paired_saving_median_ms"] >= 0.10
        and timing["wins"] >= 25
    ):
        for rotation in (17, 5907, 99173, 20260703, 3, 123, 271828, 314159):
            data_r = matrix(rotation)
            _, base_calls_r = parent(data_r, False)
            output_r, calls_r = parent(data_r, True)
            row = {
                "rotation": rotation,
                "checker": list(check_implementation(data_r, output_r)),
                "finite": bool(torch.isfinite(output_r[0]).all() and torch.isfinite(output_r[1]).all()),
                "production_fallbacks": base_calls_r,
                "candidate_fallbacks": calls_r,
            }
            rotations.append(row)
            if not row["checker"][0] or not row["finite"] or calls_r != base_calls_r:
                break
    robust = len(rotations) == 8 and all(
        row["checker"][0] and row["finite"]
        and row["production_fallbacks"] == row["candidate_fallbacks"]
        for row in rotations
    )
    result = {
        "experiment": "E1581 lowrank n192 step16 full parent",
        "submission_sha256": digest(),
        "default_queue_only": True,
        "checks": checks,
        "timing": timing,
        "rotations": rotations,
        "decision": "CONTINUE_INTEGRATION" if robust else "NO_GO",
        "submission_sha256_at_finish": digest(),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
