"""E1524: delete the first of three filtered CQR256 spectrum checkpoints."""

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
EXPECTED = "14ca06bb768613a2963372f38f55f49e8dad2589311e7f196384f0d3d590e153"
OUTPUT = ROOT / "results/e1524_mixed512_spectrum_first_cqr.json"
ORIGINAL_PRE = sub._e484_mixed_spectrum_pre
ORIGINAL_CQR = sub._e084_cholesky_orthonormalize256


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


@torch.no_grad()
def candidate_pre(data):
    count = 0

    def cqr(matrix, *args, **kwargs):
        nonlocal count
        index = count
        count += 1
        return matrix if index == 0 else ORIGINAL_CQR(matrix, *args, **kwargs)

    sub._e084_cholesky_orthonormalize256 = cqr
    try:
        return ORIGINAL_PRE(data)
    finally:
        sub._e084_cholesky_orthonormalize256 = ORIGINAL_CQR


@contextmanager
def patched(use_candidate):
    sub._e484_mixed_spectrum_pre = candidate_pre if use_candidate else ORIGINAL_PRE
    try:
        yield
    finally:
        sub._e484_mixed_spectrum_pre = ORIGINAL_PRE


@torch.no_grad()
def parent(data, use_candidate):
    with patched(use_candidate):
        return sub.custom_kernel(data)


@torch.no_grad()
def audited(data, use_candidate):
    calls = []
    original = torch.linalg.eigh

    def tracked(matrix, *args, **kwargs):
        calls.append(list(matrix.shape))
        return original(matrix, *args, **kwargs)

    torch.linalg.eigh = tracked
    try:
        output = parent(data, use_candidate)
        torch.cuda.synchronize()
    finally:
        torch.linalg.eigh = original
    return output, calls


@torch.no_grad()
def capture(data):
    captured = []

    def wrapper(matrix):
        captured.append(matrix.detach().clone())
        return ORIGINAL_PRE(matrix)

    sub._e484_mixed_spectrum_pre = wrapper
    try:
        sub.custom_kernel(data)
        torch.cuda.synchronize()
    finally:
        sub._e484_mixed_spectrum_pre = ORIGINAL_PRE
    return captured[0]


def paired(a, b, pairs=40):
    aa, bb, savings = [], [], []
    for _ in range(5):
        a(); b()
    torch.cuda.synchronize()
    for index in range(pairs):
        order = (("a", a), ("b", b)) if index % 2 == 0 else (("b", b), ("a", a))
        local = {}
        for name, fn in order:
            begin = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            begin.record(); fn(); end.record(); end.synchronize()
            local[name] = float(begin.elapsed_time(end))
        aa.append(local["a"]); bb.append(local["b"]); savings.append(local["a"] - local["b"])
    return {
        "base_median_ms": statistics.median(aa),
        "candidate_median_ms": statistics.median(bb),
        "paired_saving_median_ms": statistics.median(savings),
        "wins": sum(x > 0 for x in savings),
        "pairs": pairs,
    }


def mixed(rotation=None):
    declared = 770001 if rotation is None else _combine(770001, rotation)
    return generate_input(640, 512, 2, benchmark_input_seed(declared), "mixed")


@torch.no_grad()
def main():
    if digest() != EXPECTED:
        raise RuntimeError(digest())
    actual = mixed()
    spectrum = capture(actual)
    pre_timing = paired(lambda: ORIGINAL_PRE(spectrum), lambda: candidate_pre(spectrum), 32)
    audits = []
    for rotation in (None, 17, 5907, 99173, 20260703, 1, 2, 3, 271828, 314159):
        data = actual if rotation is None else mixed(rotation)
        production, production_calls = audited(data, False)
        candidate, candidate_calls = audited(data, True)
        row = {
            "rotation": rotation,
            "production_checker": list(check_implementation(data, production)),
            "candidate_checker": list(check_implementation(data, candidate)),
            "production_exact_calls": production_calls,
            "candidate_exact_calls": candidate_calls,
        }
        audits.append(row)
        print(row, flush=True)
    safe = all(
        row["candidate_checker"][0]
        and row["production_exact_calls"] == row["candidate_exact_calls"]
        for row in audits
    )
    parent_timing = paired(
        lambda: parent(actual, False), lambda: parent(actual, True), 48
    ) if safe else None
    result = {
        "experiment": "E1524 mixed512 spectrum first CQR deletion",
        "submission_sha256": EXPECTED,
        "spectrum_shape": list(spectrum.shape),
        "pre_timing": pre_timing,
        "audits": audits,
        "parent_timing": parent_timing,
        "decision": "PROMOTION_CANDIDATE" if (
            parent_timing is not None
            and parent_timing["paired_saving_median_ms"] >= 0.15
            and parent_timing["wins"] >= 32
        ) else "NO_GO",
        "submission_sha256_at_finish": digest(),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
