"""E1551: lower pooled n256 leaf Newton matmul precision to TF32."""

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
EXPECTED = "1847d6afd19e43bd9f579cc7b8f42425c60ac37dc019bed7121fcad71f2ff930"
OUTPUT = ROOT / "results/e1551_mixed512_leaf_newton_ablation.json"
ORIGINAL = sub._e208_dense1024_leaf_eigh
ORIGINAL_PRE = sub._e484_mixed_spectrum_pre
STATE = {"spectrum_leaf_count": 0}


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def candidate(leaves, *, final_newton=True):
    values, vectors = ORIGINAL(leaves, final_newton=False)
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("high")
    gram = vectors.mT @ vectors
    gram.mul_(-0.5)
    gram.diagonal(dim1=-2, dim2=-1).add_(1.5)
    vectors = vectors @ gram
    torch.set_float32_matmul_precision(previous)
    return values, vectors


def candidate_pre(data):
    leaves, state = ORIGINAL_PRE(data)
    STATE["spectrum_leaf_count"] = leaves.shape[0]
    return leaves, state


@contextmanager
def patched(enabled):
    sub._e208_dense1024_leaf_eigh = candidate if enabled else ORIGINAL
    sub._e484_mixed_spectrum_pre = candidate_pre if enabled else ORIGINAL_PRE
    STATE["spectrum_leaf_count"] = 0
    try:
        yield
    finally:
        sub._e208_dense1024_leaf_eigh = ORIGINAL
        sub._e484_mixed_spectrum_pre = ORIGINAL_PRE


def matrix(rotation=None):
    declared = 770001 if rotation is None else _combine(770001, rotation)
    return generate_input(640, 512, 2, benchmark_input_seed(declared), "mixed")


@torch.no_grad()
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
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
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
    }


@torch.no_grad()
def main():
    if digest() != EXPECTED:
        raise RuntimeError(digest())
    actual = matrix()
    audits = []
    for rotation in (None, 999, 17, 5907, 99173, 20260703, 1, 2, 3, 42, 123):
        data = actual if rotation is None else matrix(rotation)
        production, production_calls = audited(data, False)
        output, calls = audited(data, True)
        row = {
            "rotation": rotation,
            "production_checker": list(check_implementation(data, production)),
            "candidate_checker": list(check_implementation(data, output)),
            "production_exact_calls": production_calls,
            "candidate_exact_calls": calls,
            "q_max_abs": float((production[0] - output[0]).abs().amax()),
            "l_max_abs": float((production[1] - output[1]).abs().amax()),
        }
        audits.append(row)
        print(row, flush=True)
        del data, production, output
    safe = all(
        row["candidate_checker"][0]
        and row["production_exact_calls"] == row["candidate_exact_calls"]
        for row in audits
    )
    timing = paired(lambda: parent(actual, False), lambda: parent(actual, True)) if safe else None
    result = {
        "experiment": "E1551 mixed512 pooled leaf Newton TF32",
        "submission_sha256": EXPECTED,
        "audits": audits,
        "timing": timing,
        "decision": "PROMOTION_CANDIDATE" if (
            timing is not None
            and timing["paired_saving_median_ms"] >= 0.15
            and timing["wins"] >= 32
        ) else "NO_GO",
        "submission_sha256_at_finish": digest(),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
