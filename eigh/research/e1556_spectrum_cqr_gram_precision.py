"""E1556: spectrum CQR256 Gram precision sweep after robust final-CQR restore."""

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


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "da42d225aaad45e1cb0914f76a86ce5d5c0841053d9f505cd5f50673c8128b99"
OUTPUT = ROOT / "results/e1556_spectrum_cqr_gram_precision.json"
ORIGINAL_PRE = sub._e484_mixed_spectrum_pre
ORIGINAL_CQR = sub._e084_cholesky_orthonormalize256
STATE = {"active": False, "index": 0, "variant": "base"}


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def wrapped_cqr(matrix, **kwargs):
    index = STATE["index"]
    STATE["index"] += 1
    selected = STATE["active"] and (
        STATE["variant"] == "both"
        or STATE["variant"] == "first" and index == 0
        or STATE["variant"] == "second" and index == 1
    )
    if selected:
        kwargs["gram_precision"] = "high"
    return ORIGINAL_CQR(matrix, **kwargs)


def wrapped_pre(data):
    STATE["active"] = True
    STATE["index"] = 0
    try:
        return ORIGINAL_PRE(data)
    finally:
        STATE["active"] = False


@contextmanager
def patched(variant):
    STATE["variant"] = variant
    sub._e084_cholesky_orthonormalize256 = wrapped_cqr
    sub._e484_mixed_spectrum_pre = wrapped_pre
    try:
        yield
    finally:
        sub._e084_cholesky_orthonormalize256 = ORIGINAL_CQR
        sub._e484_mixed_spectrum_pre = ORIGINAL_PRE


def matrix(rotation=None):
    declared = 770001 if rotation is None else _combine(770001, rotation)
    return generate_input(640, 512, 2, benchmark_input_seed(declared), "mixed")


@torch.no_grad()
def parent(data, variant):
    with patched(variant):
        return sub.custom_kernel(data)


def elapsed(data, variant):
    begin = torch.cuda.Event(True); end = torch.cuda.Event(True)
    begin.record(); output = parent(data, variant); end.record(); end.synchronize(); del output
    return float(begin.elapsed_time(end))


def paired(data, variant, pairs=32):
    for _ in range(4): parent(data, "base"); parent(data, variant)
    torch.cuda.synchronize()
    base, candidate, savings = [], [], []
    for index in range(pairs):
        order = ("base", variant) if not index & 1 else (variant, "base")
        row = {selected: elapsed(data, selected) for selected in order}
        base.append(row["base"]); candidate.append(row[variant]); savings.append(row["base"] - row[variant])
    return {
        "base_median_ms": statistics.median(base),
        "candidate_median_ms": statistics.median(candidate),
        "paired_saving_median_ms": statistics.median(savings),
        "wins": sum(value > 0 for value in savings),
        "pairs": pairs,
    }


@torch.no_grad()
def main():
    if digest() != EXPECTED: raise RuntimeError(digest())
    data = matrix()
    rows = {}
    for variant in ("first", "second", "both"):
        checks = []
        for rotation in (None, 999, 17):
            current = data if rotation is None else matrix(rotation)
            output = parent(current, variant)
            checks.append({"rotation": rotation, "checker": list(check_implementation(current, output))})
            del output, current
        safe = all(row["checker"][0] for row in checks)
        timing = paired(data, variant) if safe else None
        rows[variant] = {"checks": checks, "timing": timing}
        print(variant, rows[variant], flush=True)
    result = {
        "experiment": "E1556 spectrum CQR256 Gram precision sweep",
        "submission_sha256": EXPECTED,
        "variants": rows,
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__": main()
