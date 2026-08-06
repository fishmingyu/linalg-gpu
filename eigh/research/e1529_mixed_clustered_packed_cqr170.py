"""E1529: route-local packed CQR170 for the mixed512 clustered specialist."""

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
from research.e334_cqr170_cuda import cqr as packed_cqr170


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "dc3facc1e5d6b14761c3f8bced2540b43970f2429eaf3795ea628fa0d26f27b4"
OUTPUT = ROOT / "results/e1529_mixed_clustered_packed_cqr170.json"
ORIGINAL_SOLVER = sub._clustered512_eigh_qr
ORIGINAL_CQR = sub.cholesky_orthonormalize


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


@torch.no_grad()
def candidate_solver(data, *, fast_active=False):
    calls = 0

    def cqr(matrix, **kwargs):
        nonlocal calls
        if matrix.shape[-1] == 170:
            calls += 1
            return packed_cqr170(matrix)
        return ORIGINAL_CQR(matrix, **kwargs)

    sub.cholesky_orthonormalize = cqr
    try:
        output = ORIGINAL_SOLVER(data, fast_active=fast_active)
    finally:
        sub.cholesky_orthonormalize = ORIGINAL_CQR
    if calls != 1:
        raise RuntimeError(f"expected one CQR170, got {calls}")
    return output


@contextmanager
def patched(enabled):
    sub._clustered512_eigh_qr = candidate_solver if enabled else ORIGINAL_SOLVER
    try:
        yield
    finally:
        sub._clustered512_eigh_qr = ORIGINAL_SOLVER


def parent(data, enabled):
    with patched(enabled):
        return sub.custom_kernel(data)


@torch.no_grad()
def audited(data, enabled):
    calls = []
    original = torch.linalg.eigh

    def tracked(matrix, *args, **kwargs):
        calls.append(list(matrix.shape))
        return original(matrix, *args, **kwargs)

    torch.linalg.eigh = tracked
    try:
        output = parent(data, enabled)
        torch.cuda.synchronize()
    finally:
        torch.linalg.eigh = original
    return output, calls


def elapsed(fn):
    begin, end = torch.cuda.Event(True), torch.cuda.Event(True)
    begin.record(); output = fn(); end.record(); end.synchronize()
    del output
    return float(begin.elapsed_time(end))


def paired(a, b, pairs=48):
    for _ in range(5):
        a(); b()
    torch.cuda.synchronize()
    aa, bb, savings = [], [], []
    for index in range(pairs):
        order = (("a", a), ("b", b)) if index % 2 == 0 else (("b", b), ("a", a))
        local = {name: elapsed(fn) for name, fn in order}
        aa.append(local["a"]); bb.append(local["b"]); savings.append(local["a"] - local["b"])
    return {
        "base_median_ms": statistics.median(aa),
        "candidate_median_ms": statistics.median(bb),
        "paired_saving_median_ms": statistics.median(savings),
        "wins": sum(value > 0 for value in savings),
        "pairs": pairs,
        "savings_ms": savings,
    }


def mixed(rotation=None):
    declared = 770001 if rotation is None else _combine(770001, rotation)
    return generate_input(640, 512, 2, benchmark_input_seed(declared), "mixed")


@torch.no_grad()
def main():
    if digest() != EXPECTED:
        raise RuntimeError(digest())
    packed_cqr170(torch.randn((1, 512, 170), device="cuda"))
    actual = mixed()
    audits = []
    for rotation in (None, 17, 5907, 99173, 20260703, 1, 2, 3, 271828, 314159):
        data = actual if rotation is None else mixed(rotation)
        base, base_calls = audited(data, False)
        candidate, candidate_calls = audited(data, True)
        row = {
            "rotation": rotation,
            "base_checker": list(check_implementation(data, base)),
            "candidate_checker": list(check_implementation(data, candidate)),
            "base_exact_calls": base_calls,
            "candidate_exact_calls": candidate_calls,
        }
        audits.append(row)
        print(row, flush=True)
    safe = all(
        row["candidate_checker"][0]
        and row["base_exact_calls"] == row["candidate_exact_calls"]
        for row in audits
    )
    timing = paired(lambda: parent(actual, False), lambda: parent(actual, True)) if safe else None
    result = {
        "experiment": "E1529 mixed512 route-local packed CQR170",
        "submission_sha256": EXPECTED,
        "audits": audits,
        "timing": timing,
        "decision": "PROMOTION_CANDIDATE" if (
            timing is not None
            and timing["paired_saving_median_ms"] >= 0.12
            and timing["wins"] >= 34
        ) else "NO_GO",
        "submission_sha256_at_finish": digest(),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
