"""E1526: delete the first null128 CQR before repeated projector filtering."""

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
EXPECTED = "dc3facc1e5d6b14761c3f8bced2540b43970f2429eaf3795ea628fa0d26f27b4"
OUTPUT = ROOT / "results/e1526_rankdef512_first_cqr128.json"
ORIGINAL = sub._rankdef_cqr128


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


@contextmanager
def patched(use_candidate):
    count = 0

    def cqr(matrix, **kwargs):
        nonlocal count
        index = count
        count += 1
        return matrix if use_candidate and index == 0 else ORIGINAL(matrix, **kwargs)

    sub._rankdef_cqr128 = cqr
    try:
        yield
    finally:
        sub._rankdef_cqr128 = ORIGINAL


@torch.no_grad()
def parent(data, use_candidate):
    with patched(use_candidate):
        return sub.custom_kernel(data)


@torch.no_grad()
def audited(data, use_candidate):
    calls = []
    original_eigh = torch.linalg.eigh

    def tracked(matrix, *args, **kwargs):
        calls.append(list(matrix.shape))
        return original_eigh(matrix, *args, **kwargs)

    torch.linalg.eigh = tracked
    try:
        output = parent(data, use_candidate)
        torch.cuda.synchronize()
    finally:
        torch.linalg.eigh = original_eigh
    return output, calls


def paired(a, b, pairs=48):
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


def matrix(rotation=None):
    declared = 770003 if rotation is None else _combine(770003, rotation)
    return generate_input(640, 512, 0, benchmark_input_seed(declared), "rankdef")


@torch.no_grad()
def main():
    if digest() != EXPECTED:
        raise RuntimeError(digest())
    actual = matrix()
    audits = []
    for rotation in (None, 17, 5907, 99173, 20260703, 1, 2, 3, 271828, 314159):
        data = actual if rotation is None else matrix(rotation)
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
        if not row["candidate_checker"][0]:
            break
    safe = all(
        row["candidate_checker"][0]
        and row["production_exact_calls"] == row["candidate_exact_calls"]
        for row in audits
    ) and len(audits) == 10
    timing = paired(
        lambda: parent(actual, False), lambda: parent(actual, True)
    ) if safe else None
    result = {
        "experiment": "E1526 rankdef512 first null CQR128 deletion",
        "submission_sha256": EXPECTED,
        "audits": audits,
        "timing": timing,
        "decision": "PROMOTION_CANDIDATE" if (
            timing is not None and timing["paired_saving_median_ms"] >= 0.35
            and timing["wins"] >= 34
        ) else "NO_GO",
        "submission_sha256_at_finish": digest(),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
