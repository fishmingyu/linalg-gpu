"""E1537: screen the two remaining mixed512 spectrum CQR256 checkpoints.

E1524 removed the original first checkpoint.  The current route applies two
filtered CQRs and then immediately computes a complete QR.  This experiment
individually deletes either surviving CQR, or replaces it by cheap column
normalization, and promotes nothing unless the complete mixed parent remains
correct without changing its exact-fallback behavior.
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
EXPECTED = "762521adb8c1a541167179e90463e47eb76c400d1166820b646deae10f8ceb03"
OUTPUT = ROOT / "results/e1537_mixed512_spectrum_cqr_ablation.json"
ORIGINAL_PRE = sub._e484_mixed_spectrum_pre
ORIGINAL_CQR = sub._e084_cholesky_orthonormalize256


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def normalize(matrix):
    return matrix * matrix.square().sum(dim=1, keepdim=True).rsqrt()


@torch.no_grad()
def candidate_pre(data, mode):
    count = 0

    def cqr(matrix, *args, **kwargs):
        nonlocal count
        index = count
        count += 1
        if mode == f"delete{index}":
            return matrix
        if mode == f"normalize{index}":
            return normalize(matrix)
        return ORIGINAL_CQR(matrix, *args, **kwargs)

    sub._e084_cholesky_orthonormalize256 = cqr
    try:
        result = ORIGINAL_PRE(data)
        if count != 2:
            raise RuntimeError(f"expected two CQR calls, got {count}")
        return result
    finally:
        sub._e084_cholesky_orthonormalize256 = ORIGINAL_CQR


@contextmanager
def patched(mode):
    if mode != "base":
        sub._e484_mixed_spectrum_pre = lambda data: candidate_pre(data, mode)
    try:
        yield
    finally:
        sub._e484_mixed_spectrum_pre = ORIGINAL_PRE


@torch.no_grad()
def parent(data, mode):
    with patched(mode):
        return sub.custom_kernel(data)


@torch.no_grad()
def audited(data, mode):
    calls = []
    original = torch.linalg.eigh

    def tracked(matrix, *args, **kwargs):
        calls.append(list(matrix.shape))
        return original(matrix, *args, **kwargs)

    torch.linalg.eigh = tracked
    try:
        output = parent(data, mode)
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


def mixed(rotation=None):
    declared = 770001 if rotation is None else _combine(770001, rotation)
    return generate_input(640, 512, 2, benchmark_input_seed(declared), "mixed")


def paired(a, b, pairs):
    for _ in range(4):
        a(); b()
    torch.cuda.synchronize()
    aa, bb, savings = [], [], []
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
        "wins": sum(value > 0 for value in savings),
        "pairs": pairs,
    }


@torch.no_grad()
def main():
    if digest() != EXPECTED:
        raise RuntimeError(digest())
    data = mixed()
    spectrum = capture(data)
    modes = ("delete0", "normalize0", "delete1", "normalize1")
    result = {
        "experiment": "E1537 mixed512 spectrum surviving CQR ablation",
        "submission_sha256": EXPECTED,
        "spectrum_shape": list(spectrum.shape),
        "screens": {},
    }
    base_output, base_calls = audited(data, "base")
    result["base_checker"] = list(check_implementation(data, base_output))
    result["base_exact_calls"] = base_calls
    survivors = []
    for mode in modes:
        output, calls = audited(data, mode)
        checker = list(check_implementation(data, output))
        row = {"checker": checker, "exact_calls": calls}
        if checker[0] and calls == base_calls:
            row["pre_timing"] = paired(
                lambda: ORIGINAL_PRE(spectrum),
                lambda mode=mode: candidate_pre(spectrum, mode),
                20,
            )
            survivors.append(mode)
        result["screens"][mode] = row
        print(mode, row, flush=True)
    result["audits"] = {}
    for mode in survivors:
        audits = []
        for rotation in (17, 5907, 99173, 20260703, 1, 2, 3, 271828, 314159):
            rotated = mixed(rotation)
            production, production_calls = audited(rotated, "base")
            candidate, candidate_calls = audited(rotated, mode)
            row = {
                "rotation": rotation,
                "production_checker": list(check_implementation(rotated, production)),
                "candidate_checker": list(check_implementation(rotated, candidate)),
                "production_exact_calls": production_calls,
                "candidate_exact_calls": candidate_calls,
            }
            audits.append(row)
            print(mode, row, flush=True)
        result["audits"][mode] = audits
        if all(row["candidate_checker"][0] and row["candidate_exact_calls"] == row["production_exact_calls"] for row in audits):
            result["screens"][mode]["parent_timing"] = paired(
                lambda: parent(data, "base"),
                lambda mode=mode: parent(data, mode),
                40,
            )
    result["submission_sha256_at_finish"] = digest()
    result["submission_modified"] = False
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
