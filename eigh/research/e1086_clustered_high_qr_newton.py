"""E1086: tensor-core clustered active QR followed by one polar correction."""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import statistics

import torch

import submission as sub
from reference import check_implementation
from research.e1080_clustered_active_qr_high import matrix
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "04613c2103fef2338bbb2e192494fbafdaad1f35e4325a7e8e538c2fa15af45f"
OUTPUT = ROOT / "results/e1086_clustered_high_qr_newton.json"
ORIGINAL = sub._clustered_qr_active176


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


@torch.no_grad()
def candidate(seed, correction_precision="high"):
    previous = torch.get_float32_matmul_precision()
    try:
        torch.set_float32_matmul_precision("high")
        vectors = ORIGINAL(seed)
        torch.set_float32_matmul_precision(correction_precision)
        gram = vectors.mT @ vectors
        gram.mul_(-0.5)
        gram.diagonal(dim1=-2, dim2=-1).add_(1.5)
        return vectors @ gram
    finally:
        torch.set_float32_matmul_precision(previous)


@contextmanager
def patched(mode):
    if mode is None:
        sub._clustered_qr_active176 = ORIGINAL
    else:
        sub._clustered_qr_active176 = lambda seed: candidate(seed, mode)
    try:
        yield
    finally:
        sub._clustered_qr_active176 = ORIGINAL


@torch.no_grad()
def parent(data, mode):
    with patched(mode):
        return sub.custom_kernel(data)


def elapsed(function):
    clear_l2_cache(); begin, end = torch.cuda.Event(True), torch.cuda.Event(True)
    begin.record(); output = function(); end.record(); end.synchronize()
    value = float(begin.elapsed_time(end)); del output
    return value


def paired(data, mode, pairs=20):
    for local in (None, mode, mode, None):
        output = parent(data, local); del output
    torch.cuda.synchronize()
    base, trial, savings = [], [], []
    for index in range(pairs):
        order = (None, mode) if not index & 1 else (mode, None)
        row = {local: elapsed(lambda local=local: parent(data, local)) for local in order}
        base.append(row[None]); trial.append(row[mode]); savings.append(row[None] - row[mode])
    return {
        "base_median_ms": statistics.median(base),
        "candidate_median_ms": statistics.median(trial),
        "paired_saving_median_ms": statistics.median(savings),
        "wins": sum(value > 0 for value in savings),
        "pairs": pairs,
        "base_samples_ms": base,
        "candidate_samples_ms": trial,
        "paired_savings_ms": savings,
    }


@torch.no_grad()
def main():
    if digest() != EXPECTED:
        raise RuntimeError(digest())
    data = matrix()
    rows = {}
    for mode in ("high", "highest"):
        output = parent(data, mode)
        checker = list(check_implementation(data, output)); del output
        timing = paired(data, mode) if checker[0] else None
        rows[mode] = {"checker": checker, "timing": timing}
        print(mode, rows[mode], flush=True)
    result = {
        "experiment": "E1086 clustered high active QR plus Newton",
        "submission_sha256": EXPECTED,
        "rows": rows,
        "submission_sha256_at_finish": digest(),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
