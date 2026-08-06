"""E1379: current-source retest deleting two pre-complete-QR null polar steps."""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import inspect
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
EXPECTED = "5197280f9c0b6d539243b39509ceca091185c5731f0f3be8fe946018088f6337"
OUTPUT = ROOT / "results/e1379_nearrank_null_polar0_retest.json"
ORIGINAL = sub.nearrank1024_qr_candidate
ORIGINAL_EIGH = torch.linalg.eigh
ROTATIONS = (
    17, 5907, 99173, 20260703,
    1, 3, 7, 31, 42, 127, 257, 1021,
    7919, 65536, 104729, 271828, 314159, 999983,
    20260704, 42424242,
)


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def build_candidate():
    source = inspect.getsource(ORIGINAL).replace(
        "def nearrank1024_qr_candidate (",
        "def e1379_nearrank1024_qr_candidate (",
        1,
    )
    block = """    for _ in range (2 ):
        gram =null .mT @null 
        gram .mul_ (-0.5 )
        gram .diagonal (dim1 =-2 ,dim2 =-1 ).add_ (1.5 )
        null =null @gram 
"""
    if source.count(block) != 1:
        raise RuntimeError("null polar anchor changed")
    namespace = dict(sub.__dict__)
    exec(compile(source.replace(block, "", 1), __file__, "exec"), namespace)
    return namespace["e1379_nearrank1024_qr_candidate"]


CANDIDATE = build_candidate()


@contextmanager
def patched(enabled):
    sub.nearrank1024_qr_candidate = CANDIDATE if enabled else ORIGINAL
    try:
        yield
    finally:
        sub.nearrank1024_qr_candidate = ORIGINAL


def matrix(rotation=None):
    declared = 770005 if rotation is None else _combine(770005, rotation)
    return generate_input(
        60, 1024, 0, benchmark_input_seed(declared), "nearrank"
    )


@torch.no_grad()
def parent(data, enabled, audit=False):
    fallbacks = []

    def eigh_wrapper(matrix, *args, **kwargs):
        if matrix.ndim == 3 and matrix.shape[-2:] == (1024, 1024):
            fallbacks.append(int(matrix.shape[0]))
        return ORIGINAL_EIGH(matrix, *args, **kwargs)

    with patched(enabled):
        if audit:
            torch.linalg.eigh = eigh_wrapper
        try:
            output = sub.custom_kernel(data)
        finally:
            torch.linalg.eigh = ORIGINAL_EIGH
    return output, fallbacks


def elapsed(data, enabled):
    clear_l2_cache()
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    begin.record()
    output, _ = parent(data, enabled)
    end.record()
    end.synchronize()
    value = float(begin.elapsed_time(end))
    del output
    return value


def paired(data, pairs=32):
    parent(data, False)
    parent(data, True)
    torch.cuda.synchronize()
    base, trial, savings = [], [], []
    for pair in range(pairs):
        order = (False, True) if not pair & 1 else (True, False)
        row = {enabled: elapsed(data, enabled) for enabled in order}
        base.append(row[False])
        trial.append(row[True])
        savings.append(row[False] - row[True])
    return {
        "production_median_ms": statistics.median(base),
        "candidate_median_ms": statistics.median(trial),
        "paired_saving_median_ms": statistics.median(savings),
        "paired_saving_mean_ms": statistics.fmean(savings),
        "wins": sum(value > 0 for value in savings),
        "pairs": pairs,
        "production_ms": base,
        "candidate_ms": trial,
        "paired_savings_ms": savings,
    }


@torch.no_grad()
def main():
    if digest() != EXPECTED:
        raise RuntimeError(digest())
    checks = []
    for rotation in (None, *ROTATIONS):
        data = matrix(rotation)
        output, fallbacks = parent(data, True, audit=True)
        checker = list(check_implementation(data, output))
        row = {
            "rotation": rotation,
            "checker": checker,
            "fallback_batches": fallbacks,
        }
        checks.append(row)
        print(json.dumps(row), flush=True)
        del output, data
        if not checker[0]:
            break
    actual = matrix()
    timing = paired(actual) if all(row["checker"][0] for row in checks) else None
    result = {
        "experiment": "E1379 nearrank null polar0 current retest",
        "submission_sha256": EXPECTED,
        "checks": checks,
        "timing": timing,
        "decision": (
            "ADVANCE_TO_WIDE_FUZZ"
            if timing is not None
            and not checks[0]["fallback_batches"]
            and timing["paired_saving_median_ms"] >= 0.10
            and timing["wins"] >= 24
            else "NO_GO"
        ),
        "submission_sha256_at_finish": digest(),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"timing": timing, "decision": result["decision"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
