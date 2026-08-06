"""E1163: source-locked parent A/B for the fused nearrank1024 certificate."""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import statistics

import torch

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "72ae322723c9ae197c4e3294f682c24814b89517697ed43d169ab3e851692293"
OUTPUT = ROOT / "results/e1165_nearrank_certificate_integrated_ab.json"
ORIGINAL_SUPPORT = sub._e1163_supported_nearrank_certificate


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


@contextmanager
def enabled(value):
    sub._e1163_supported_nearrank_certificate = (
        ORIGINAL_SUPPORT if value else lambda *args, **kwargs: False
    )
    try:
        yield
    finally:
        sub._e1163_supported_nearrank_certificate = ORIGINAL_SUPPORT


@torch.no_grad()
def parent(data, fused):
    with enabled(fused):
        return sub.custom_kernel(data)


def elapsed(data, fused):
    clear_l2_cache()
    begin, end = torch.cuda.Event(True), torch.cuda.Event(True)
    begin.record()
    output = parent(data, fused)
    end.record()
    end.synchronize()
    value = float(begin.elapsed_time(end))
    del output
    return value


def paired(data, pairs=32):
    for value in (False, True, True, False):
        output = parent(data, value)
        del output
    torch.cuda.synchronize()
    base, trial, savings = [], [], []
    for index in range(pairs):
        order = (False, True) if not index & 1 else (True, False)
        row = {value: elapsed(data, value) for value in order}
        base.append(row[False])
        trial.append(row[True])
        savings.append(row[False] - row[True])
    return {
        "baseline_median_ms": statistics.median(base),
        "candidate_median_ms": statistics.median(trial),
        "paired_saving_median_ms": statistics.median(savings),
        "wins": sum(value > 0 for value in savings),
        "pairs": pairs,
        "baseline_samples_ms": base,
        "candidate_samples_ms": trial,
        "paired_savings_ms": savings,
    }


@torch.no_grad()
def main():
    if digest() != EXPECTED:
        raise RuntimeError(digest())
    data = generate_input(
        60, 1024, 0, benchmark_input_seed(770005), "nearrank"
    )
    baseline = parent(data, False)
    candidate = parent(data, True)
    parity = {
        "vectors": bool(torch.equal(baseline[0], candidate[0])),
        "values": bool(torch.equal(baseline[1], candidate[1])),
    }
    checker = list(check_implementation(data, candidate))
    del baseline, candidate
    result = {
        "experiment": "E1163 integrated nearrank1024 fused certificate",
        "submission_sha256": EXPECTED,
        "output_bitwise": parity,
        "checker": checker,
        "parent_timing": paired(data),
        "submission_sha256_at_finish": digest(),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
