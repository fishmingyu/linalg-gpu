"""E1476: structured active352 repair instead of a full-rank Newton step."""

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
from research import e1475_geometric_ieee_replay_no_newton as base
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = base.EXPECTED
OUTPUT = ROOT / "results/e1476_geometric_structured_completion_repair.json"
ORIGINAL = sub._active352_completion


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


@torch.no_grad()
def newton(matrix):
    gram = matrix.mT @ matrix
    return torch.baddbmm(matrix, matrix, gram, beta=1.5, alpha=-0.5)


@torch.no_grad()
def repair(result, mode, precision):
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision(precision)
    dominant, null = result[:, :, :352], result[:, :, 352:]
    if mode in ("dominant_cross", "dominant_cross2", "block_cross"):
        dominant = newton(dominant)
    if mode == "block_cross":
        null = newton(null)
    cross = dominant.mT @ null
    null = torch.baddbmm(null, dominant, cross, beta=1.0, alpha=-1.0)
    if mode == "dominant_cross2":
        cross = dominant.mT @ null
        null = torch.baddbmm(null, dominant, cross, beta=1.0, alpha=-1.0)
    output = torch.cat((dominant, null), dim=-1)
    output = sub.normalize_columns_(output.contiguous())
    torch.set_float32_matmul_precision(previous)
    return output


def make(replay, mode, precision):
    raw = base.CANDIDATES[f"{replay}_raw"]
    @torch.no_grad()
    def candidate(matrix):
        return repair(raw(matrix), mode, precision)
    return candidate


@contextmanager
def patched(function):
    sub._active352_completion = function
    try:
        yield
    finally:
        sub._active352_completion = ORIGINAL


def matrix_for(rotation=None):
    declared = 780007 if rotation is None else _combine(780007, rotation)
    return generate_input(
        60, 1024, 0, benchmark_input_seed(declared),
        "lapack_dense_geometric_spectrum",
    )


@torch.no_grad()
def parent(matrix, function=None):
    if function is None:
        return sub.custom_kernel(matrix)
    with patched(function):
        return sub.custom_kernel(matrix)


@torch.no_grad()
def elapsed(fn):
    clear_l2_cache()
    begin, end = torch.cuda.Event(True), torch.cuda.Event(True)
    begin.record(); output = fn(); end.record(); end.synchronize()
    value = float(begin.elapsed_time(end)); del output
    return value


@torch.no_grad()
def main():
    if digest() != EXPECTED:
        raise RuntimeError(digest())
    actual = matrix_for()
    configs = [
        ("high", "dominant_cross", "high"),
        ("high", "dominant_cross2", "high"),
        ("high", "block_cross", "high"),
        ("ieee", "dominant_cross", "high"),
        ("ieee", "dominant_cross2", "high"),
        ("ieee", "block_cross", "high"),
        ("high", "dominant_cross", "highest"),
        ("ieee", "dominant_cross", "highest"),
    ]
    rows = []
    for replay, mode, precision in configs:
        function = make(replay, mode, precision)
        output = parent(actual, function)
        check = list(check_implementation(actual, output))
        rotations = []
        if check[0]:
            for rotation in (17, 5907, 99173, 20260703):
                matrix = matrix_for(rotation)
                candidate = parent(matrix, function)
                rotations.append({
                    "rotation": rotation,
                    "checker": list(check_implementation(matrix, candidate)),
                })
                if not rotations[-1]["checker"][0]:
                    break
        viable = check[0] and all(row["checker"][0] for row in rotations)
        samples = [elapsed(lambda: parent(actual, function))
                   for _ in range(7)] if viable else []
        row = {
            "replay": replay, "repair": mode, "precision": precision,
            "checker": check, "rotations": rotations,
            "samples_ms": samples,
            "median_ms": statistics.median(samples) if samples else None,
        }
        rows.append(row)
        print(json.dumps(row, indent=2), flush=True)
    baseline = [elapsed(lambda: parent(actual)) for _ in range(9)]
    OUTPUT.write_text(json.dumps({
        "experiment": "E1476 geometric structured completion repair",
        "submission_sha256": EXPECTED,
        "baseline_samples_ms": baseline,
        "baseline_median_ms": statistics.median(baseline),
        "variants": rows,
        "submission_sha256_at_finish": digest(),
        "submission_modified": False,
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
