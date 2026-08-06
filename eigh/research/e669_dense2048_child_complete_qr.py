"""Reuse the n1024 one-sided complete-QR finish in dense2048 children."""

from __future__ import annotations

import contextlib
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
EXPECTED_HASH = "e36a4fafb0f4920d1101f9b76b06a7835a5d5d06f683aae2536933a7aab52949"
ORIGINAL = sub.spectral_split_fast_cholesky


def source_hash():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def matrix_for(global_seed=None):
    declared = 224466
    if global_seed is not None:
        declared = _combine(declared, global_seed)
    return generate_input(8, 2048, 1, benchmark_input_seed(declared))


def candidate_split(matrix, **kwargs):
    if matrix.shape[-1] == 1024 and kwargs.get("asymmetric_high_iterations") is not None:
        kwargs["asymmetric_complete_qr"] = True
    return ORIGINAL(matrix, **kwargs)


@contextlib.contextmanager
def variant(candidate):
    sub.spectral_split_fast_cholesky = candidate_split if candidate else ORIGINAL
    try:
        yield
    finally:
        sub.spectral_split_fast_cholesky = ORIGINAL


@torch.no_grad()
def parent(matrix, candidate):
    with variant(candidate):
        return sub.custom_kernel(matrix)


def elapsed(function):
    clear_l2_cache()
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    begin.record(); output = function(); end.record(); end.synchronize()
    value = float(begin.elapsed_time(end))
    del output
    return value


def paired(matrix, pairs=24):
    old = lambda: parent(matrix, False)
    new = lambda: parent(matrix, True)
    old(); new(); new(); old(); torch.cuda.synchronize()
    production, trial, savings = [], [], []
    for index in range(pairs):
        order = (("old", old), ("new", new)) if index % 2 == 0 else (("new", new), ("old", old))
        row = {}
        for name, function in order:
            row[name] = elapsed(function)
        production.append(row["old"]); trial.append(row["new"])
        savings.append(row["old"] - row["new"])
    return {
        "production_ms": statistics.median(production),
        "candidate_ms": statistics.median(trial),
        "paired_saving_ms": statistics.median(savings),
        "wins": sum(value > 0 for value in savings),
        "pairs": pairs,
        "production_samples": production,
        "candidate_samples": trial,
    }


@torch.no_grad()
def main():
    if source_hash() != EXPECTED_HASH:
        raise RuntimeError(f"source drift: {source_hash()}")
    seeds = (None, 17, 5907, 99173, 20260703, 1, 31, 65535)
    checks = []
    for seed in seeds:
        matrix = matrix_for(seed)
        output = parent(matrix, True)
        checker = check_implementation(matrix, output)
        checks.append({"seed": seed, "checker": checker})
        print(seed, checker, flush=True)
        if not checker[0]:
            break
    timing = None
    if len(checks) == len(seeds) and all(row["checker"][0] for row in checks):
        timing = paired(matrix_for())
        print(timing, flush=True)
    result = {
        "experiment": "E669 dense2048 n1024 child complete-QR finish",
        "source_hash": EXPECTED_HASH,
        "checks": checks,
        "parent24": timing,
        "source_hash_after": source_hash(),
    }
    (ROOT / "results/e669_dense2048_child_complete_qr.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
