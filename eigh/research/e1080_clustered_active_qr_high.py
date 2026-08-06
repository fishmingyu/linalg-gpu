"""E1080: run only clustered512's active176 compact QR at high precision."""

from __future__ import annotations

from contextlib import contextmanager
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
EXPECTED = "9a1cc35524cb061d13a890f97ffa95fe164aed5b95ad11235f93437fc0c82f86"
OUTPUT = ROOT / "results/e1080_clustered_active_qr_high.json"
ORIGINAL = sub._clustered_qr_active176


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


@torch.no_grad()
def candidate(matrix):
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("high")
    try:
        return ORIGINAL(matrix)
    finally:
        torch.set_float32_matmul_precision(previous)


@contextmanager
def patched(enabled):
    sub._clustered_qr_active176 = candidate if enabled else ORIGINAL
    try:
        yield
    finally:
        sub._clustered_qr_active176 = ORIGINAL


def matrix(rotation=None):
    declared = 770004 if rotation is None else _combine(770004, rotation)
    return generate_input(640, 512, 0, benchmark_input_seed(declared), "clustered")


@torch.no_grad()
def parent(data, enabled):
    with patched(enabled):
        return sub.custom_kernel(data)


def elapsed(function):
    clear_l2_cache()
    begin, end = torch.cuda.Event(True), torch.cuda.Event(True)
    begin.record(); output = function(); end.record(); end.synchronize()
    value = float(begin.elapsed_time(end)); del output
    return value


def paired(data, pairs=28):
    for enabled in (False, True, True, False):
        output = parent(data, enabled); del output
    torch.cuda.synchronize()
    base, trial, savings = [], [], []
    for index in range(pairs):
        order = (False, True) if not index & 1 else (True, False)
        row = {enabled: elapsed(lambda enabled=enabled: parent(data, enabled)) for enabled in order}
        base.append(row[False]); trial.append(row[True]); savings.append(row[False] - row[True])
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
    if torch.cuda.current_stream() != torch.cuda.default_stream():
        raise RuntimeError("default CUDA queue required")
    data = matrix()
    output = parent(data, True)
    checker = list(check_implementation(data, output)); del output
    timing = paired(data) if checker[0] else None
    rotations = []
    if timing is not None and timing["paired_saving_median_ms"] >= 0.25:
        for rotation in (17, 5907, 99173, 20260703, 3, 42, 123, 1729, 271828, 314159):
            local = matrix(rotation)
            output = parent(local, True)
            row = {"rotation": rotation, "checker": list(check_implementation(local, output))}
            rotations.append(row); del local, output
            print(row, flush=True)
            if not row["checker"][0]:
                break
    result = {
        "experiment": "E1080 clustered active176 QR high precision",
        "submission_sha256": EXPECTED,
        "checker": checker,
        "timing": timing,
        "rotations": rotations,
        "decision": "PROMOTE" if len(rotations) == 10 and all(r["checker"][0] for r in rotations) else "NO_GO",
        "submission_sha256_at_finish": digest(),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
