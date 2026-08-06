"""E1385: retest all-TF32 n160 leaf replay under the current dense512 guard."""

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
from research import e1273_selective_leaf_replay_tf32 as selective
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "60029b20fd297b98d128eb3807a8ed47a74532200d25f10da413a10a9c925cbc"
OUTPUT = ROOT / "results/e1385_dense512_guarded_tf32_leaf.json"
ORIGINAL = sub._tensor_wy_backtransform_saved_
CALL_BATCHES: list[int] = []


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


@torch.no_grad()
def wrapper(vectors, saved, *, factor_warps=4, block_cols=64, use_tf32=None):
    if vectors.shape[-1] != 160:
        return ORIGINAL(
            vectors,
            saved,
            factor_warps=factor_warps,
            block_cols=block_cols,
            use_tf32=use_tf32,
        )
    CALL_BATCHES.append(vectors.shape[0])
    selective.TARGET = 160
    selective.MASK = 31
    try:
        return selective.replay(
            vectors,
            saved,
            factor_warps=factor_warps,
            block_cols=block_cols,
        )
    finally:
        selective.TARGET = 0
        selective.MASK = 0


@contextmanager
def patched(enabled):
    sub._tensor_wy_backtransform_saved_ = wrapper if enabled else ORIGINAL
    try:
        yield
    finally:
        sub._tensor_wy_backtransform_saved_ = ORIGINAL


def matrix(rotation=None):
    declared = 1029 if rotation is None else _combine(1029, rotation)
    return generate_input(640, 512, 2, benchmark_input_seed(declared), "dense")


@torch.no_grad()
def parent(data, enabled):
    with patched(enabled):
        return sub.custom_kernel(data)


@torch.no_grad()
def elapsed(data, enabled):
    clear_l2_cache()
    start, end = torch.cuda.Event(True), torch.cuda.Event(True)
    start.record()
    output = parent(data, enabled)
    end.record()
    end.synchronize()
    value = float(start.elapsed_time(end))
    del output
    return value


@torch.no_grad()
def paired(data, pairs=24):
    parent(data, False)
    parent(data, True)
    torch.cuda.synchronize()
    baseline, candidate, savings = [], [], []
    for index in range(pairs):
        row = {}
        order = (False, True) if index % 2 == 0 else (True, False)
        for enabled in order:
            row[enabled] = elapsed(data, enabled)
        baseline.append(row[False])
        candidate.append(row[True])
        savings.append(row[False] - row[True])
    return {
        "baseline_median_ms": statistics.median(baseline),
        "candidate_median_ms": statistics.median(candidate),
        "paired_saving_median_ms": statistics.median(savings),
        "wins": sum(value > 0 for value in savings),
        "pairs": pairs,
        "baseline_ms": baseline,
        "candidate_ms": candidate,
        "paired_savings_ms": savings,
    }


@torch.no_grad()
def main():
    if digest() != EXPECTED:
        raise RuntimeError(digest())
    actual = matrix()
    CALL_BATCHES.clear()
    checker = list(check_implementation(actual, parent(actual, True)))
    actual_calls = CALL_BATCHES.copy()
    timing = paired(actual)
    rotations = []
    for rotation in (1, 2, 3, 4, 5, 7, 11, 17, 29, 42, 67, 123, 257, 1021,
                     5907, 99173, 20260703, 1049, 1060, 65537):
        data = matrix(rotation)
        CALL_BATCHES.clear()
        result = list(check_implementation(data, parent(data, True)))
        row = {
            "rotation": rotation,
            "checker": result,
            "leaf_call_batches": CALL_BATCHES.copy(),
        }
        rotations.append(row)
        print(json.dumps(row), flush=True)
        del data
    result = {
        "experiment": "E1385 guarded all-TF32 n160 leaf replay",
        "submission_sha256": EXPECTED,
        "actual_checker": checker,
        "actual_leaf_call_batches": actual_calls,
        "timing": timing,
        "rotations": rotations,
        "all_pass": checker[0] and all(row["checker"][0] for row in rotations),
        "submission_sha256_at_finish": digest(),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({key: result[key] for key in (
        "actual_checker", "actual_leaf_call_batches", "timing", "all_pass"
    )}, indent=2), flush=True)


if __name__ == "__main__":
    main()
