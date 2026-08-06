"""E1550: replace spectrum's necessary final CQR by one Newton polar step."""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import statistics

import torch

import submission as sub
from reference import check_implementation
from research.e1544_mixed512_lowrank_residual_scores import mixed


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "1847d6afd19e43bd9f579cc7b8f42425c60ac37dc019bed7121fcad71f2ff930"
OUTPUT = ROOT / "results/e1550_spectrum_final_cqr_newton.json"
ORIGINAL_PRE = sub._e484_mixed_spectrum_pre
ORIGINAL_CQR = sub._e084_cholesky_orthonormalize256


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


@torch.no_grad()
def newton(matrix, precision):
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision(precision)
    try:
        gram = matrix.mT @ matrix
        gram.mul_(-0.5)
        gram.diagonal(dim1=-2, dim2=-1).add_(1.5)
        return matrix @ gram
    finally:
        torch.set_float32_matmul_precision(previous)


@torch.no_grad()
def candidate_pre(data, precision):
    count = 0

    def cqr(matrix, *args, **kwargs):
        nonlocal count
        index = count
        count += 1
        return newton(matrix, precision) if index == 1 else ORIGINAL_CQR(matrix, *args, **kwargs)

    sub._e084_cholesky_orthonormalize256 = cqr
    try:
        result = ORIGINAL_PRE(data)
        if count != 2:
            raise RuntimeError(count)
        return result
    finally:
        sub._e084_cholesky_orthonormalize256 = ORIGINAL_CQR


@contextmanager
def patched(precision):
    sub._e484_mixed_spectrum_pre = ORIGINAL_PRE if precision is None else lambda data: candidate_pre(data, precision)
    try:
        yield
    finally:
        sub._e484_mixed_spectrum_pre = ORIGINAL_PRE


@torch.no_grad()
def parent(data, precision, calls=None):
    original_eigh = torch.linalg.eigh
    if calls is not None:
        def tracked(matrix, *args, **kwargs):
            if matrix.ndim == 3 and matrix.shape[-1] == 512:
                calls.append(list(matrix.shape))
            return original_eigh(matrix, *args, **kwargs)
        torch.linalg.eigh = tracked
    try:
        with patched(precision):
            return sub.custom_kernel(data)
    finally:
        torch.linalg.eigh = original_eigh


def paired(data, precision, pairs=48):
    for _ in range(4):
        parent(data, None); parent(data, precision)
    torch.cuda.synchronize()
    rows = []
    for index in range(pairs):
        order = (None, precision) if index % 2 == 0 else (precision, None)
        local = {}
        for selected in order:
            begin = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            begin.record(); parent(data, selected); end.record(); end.synchronize()
            local["base" if selected is None else "candidate"] = float(begin.elapsed_time(end))
        rows.append(local)
    savings = [row["base"] - row["candidate"] for row in rows]
    return {
        "base_median_ms": statistics.median(row["base"] for row in rows),
        "candidate_median_ms": statistics.median(row["candidate"] for row in rows),
        "paired_saving_median_ms": statistics.median(savings),
        "wins": sum(value > 0 for value in savings),
        "pairs": pairs,
    }


@torch.no_grad()
def main():
    if digest() != EXPECTED:
        raise RuntimeError(digest())
    public = mixed()
    rotations = (None, 17, 5907, 99173, 20260703, 1, 2, 3, 271828, 314159, 999, 42, 123, 1729, 65537, 675891, 8675309)
    result = {
        "experiment": "E1550 spectrum final CQR to Newton",
        "submission_sha256": EXPECTED,
        "variants": {},
    }
    for precision in ("high", "highest"):
        audits = []
        for rotation in rotations:
            data = public if rotation is None else mixed(rotation)
            base_calls, trial_calls = [], []
            production = parent(data, None, base_calls)
            trial = parent(data, precision, trial_calls)
            torch.cuda.synchronize()
            row = {
                "rotation": rotation,
                "production_checker": list(check_implementation(data, production)),
                "candidate_checker": list(check_implementation(data, trial)),
                "production_exact_calls": base_calls,
                "candidate_exact_calls": trial_calls,
                "q_max_abs": float((production[0] - trial[0]).abs().amax()),
                "l_max_abs": float((production[1] - trial[1]).abs().amax()),
            }
            audits.append(row)
            print(precision, row, flush=True)
            if not row["candidate_checker"][0] or base_calls != trial_calls:
                break
        safe = len(audits) == len(rotations) and all(row["candidate_checker"][0] and row["production_exact_calls"] == row["candidate_exact_calls"] for row in audits)
        timing = paired(public, precision) if safe else None
        result["variants"][precision] = {"audits": audits, "parent_timing": timing}
    result["submission_sha256_at_finish"] = digest()
    result["submission_modified"] = False
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
