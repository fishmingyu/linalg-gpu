"""E1542: remove dense/PSD column normalization immediately before QR.

The n320 range seed is consumed by a complete Householder QR, so independent
column scaling is mathematically redundant.  This rechecks the old E263 skip
arm against the much newer owned-n320/final-Newton route and rotated parents.
"""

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
EXPECTED = "ff7382a771ac5cee038d9713a749da3686aadee5e679680510c73177159a5d33"
OUTPUT = ROOT / "results/e1542_mixed512_dense_skip_range_normalize.json"
ORIGINAL_DENSE = sub.mixed_dense_fast
ORIGINAL_NORMALIZE = sub.normalize_columns_


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


@torch.no_grad()
def candidate_dense(data, **kwargs):
    sub.normalize_columns_ = lambda matrix: matrix
    try:
        return ORIGINAL_DENSE(data, **kwargs)
    finally:
        sub.normalize_columns_ = ORIGINAL_NORMALIZE


@contextmanager
def patched(enabled):
    sub.mixed_dense_fast = candidate_dense if enabled else ORIGINAL_DENSE
    try:
        yield
    finally:
        sub.mixed_dense_fast = ORIGINAL_DENSE


@torch.no_grad()
def parent(data, enabled):
    with patched(enabled):
        return sub.custom_kernel(data)


def mixed(rotation=None):
    declared = 770001 if rotation is None else _combine(770001, rotation)
    return generate_input(640, 512, 2, benchmark_input_seed(declared), "mixed")


def paired(data, pairs=36):
    for _ in range(4):
        parent(data, False); parent(data, True)
    torch.cuda.synchronize()
    base, trial, savings = [], [], []
    for index in range(pairs):
        order = (False, True) if index % 2 == 0 else (True, False)
        local = {}
        for enabled in order:
            begin = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            begin.record(); parent(data, enabled); end.record(); end.synchronize()
            local[enabled] = float(begin.elapsed_time(end))
        base.append(local[False]); trial.append(local[True]); savings.append(local[False] - local[True])
    return {
        "base_median_ms": statistics.median(base),
        "candidate_median_ms": statistics.median(trial),
        "paired_saving_median_ms": statistics.median(savings),
        "wins": sum(value > 0 for value in savings),
        "pairs": pairs,
    }


@torch.no_grad()
def main():
    if digest() != EXPECTED:
        raise RuntimeError(digest())
    audits = []
    public = mixed()
    for rotation in (None, 17, 5907, 99173, 20260703, 1, 2, 3, 271828, 314159):
        data = public if rotation is None else mixed(rotation)
        output = parent(data, True)
        torch.cuda.synchronize()
        row = {"rotation": rotation, "checker": list(check_implementation(data, output))}
        audits.append(row)
        print(row, flush=True)
        if not row["checker"][0]:
            break
    timing = paired(public) if len(audits) == 10 and all(row["checker"][0] for row in audits) else None
    result = {
        "experiment": "E1542 mixed512 dense/PSD skip pre-QR normalization",
        "submission_sha256": EXPECTED,
        "audits": audits,
        "parent_timing": timing,
        "decision": "PROMOTION_CANDIDATE" if timing and timing["paired_saving_median_ms"] >= 0.1 else "NO_GO",
        "submission_sha256_at_finish": digest(),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
