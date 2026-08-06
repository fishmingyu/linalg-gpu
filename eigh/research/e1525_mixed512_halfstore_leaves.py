"""E1525: use FP16 shared working triangles for mixed512's n256 leaf pool."""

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
from research import e784_dense1024_leaf_halfstore as halfstore
from research.benchmark_inputs import benchmark_input_seed


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "dc3facc1e5d6b14761c3f8bced2540b43970f2429eaf3795ea628fa0d26f27b4"
OUTPUT = ROOT / "results/e1525_mixed512_halfstore_leaves.json"
ORIGINAL = sub._e208_dense1024_leaf_eigh


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


@torch.no_grad()
def candidate(leaves, *, final_newton=True):
    saved, diagonal, off_diagonal = halfstore.candidate_reduce(leaves)
    vectors = torch.empty_like(leaves)
    values = torch.empty_like(diagonal)
    workspace = torch.empty_like(leaves)
    sub._e208_solve256_kernel().launch(
        (leaves.shape[0], 1, 1), (256, 1, 1),
        (diagonal, off_diagonal, vectors, values, workspace),
    )
    vectors = sub.repair_twisted256_adjacent(
        vectors, values, gap_threshold=1.0e-4
    )
    vectors = sub._tensor_wy_backtransform_saved_(vectors, saved)
    if final_newton:
        previous = torch.get_float32_matmul_precision()
        torch.set_float32_matmul_precision("highest")
        gram = vectors.mT @ vectors
        gram.mul_(-0.5)
        gram.diagonal(dim1=-2, dim2=-1).add_(1.5)
        vectors = vectors @ gram
        torch.set_float32_matmul_precision(previous)
    return values, vectors


@contextmanager
def patched(use_candidate):
    sub._e208_dense1024_leaf_eigh = candidate if use_candidate else ORIGINAL
    try:
        yield
    finally:
        sub._e208_dense1024_leaf_eigh = ORIGINAL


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


def mixed(rotation=None):
    declared = 770001 if rotation is None else _combine(770001, rotation)
    return generate_input(640, 512, 2, benchmark_input_seed(declared), "mixed")


@torch.no_grad()
def main():
    if digest() != EXPECTED:
        raise RuntimeError(digest())
    halfstore.candidate_kernel()
    actual = mixed()
    audits = []
    for rotation in (None, 17, 5907, 99173, 20260703, 1, 2, 3, 271828, 314159):
        data = actual if rotation is None else mixed(rotation)
        production, production_calls = audited(data, False)
        output, calls = audited(data, True)
        row = {
            "rotation": rotation,
            "production_checker": list(check_implementation(data, production)),
            "candidate_checker": list(check_implementation(data, output)),
            "production_exact_calls": production_calls,
            "candidate_exact_calls": calls,
        }
        audits.append(row)
        print(row, flush=True)
    safe = all(
        row["candidate_checker"][0]
        and row["production_exact_calls"] == row["candidate_exact_calls"]
        for row in audits
    )
    timing = paired(
        lambda: parent(actual, False), lambda: parent(actual, True)
    ) if safe else None
    result = {
        "experiment": "E1525 mixed512 FP16 shared n256 leaves",
        "submission_sha256": EXPECTED,
        "audits": audits,
        "timing": timing,
        "decision": "PROMOTION_CANDIDATE" if (
            timing is not None and timing["paired_saving_median_ms"] >= 0.15
            and timing["wins"] >= 32
        ) else "NO_GO",
        "submission_sha256_at_finish": digest(),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
