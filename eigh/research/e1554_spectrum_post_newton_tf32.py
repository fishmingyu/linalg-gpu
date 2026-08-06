"""E1554: lower mixed512 spectrum final Newton to TF32 after restored CQR."""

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
EXPECTED = "9ee55477fb58aabef6c558441338aadaecb4c649fe9efebd82847dbb98872938"
OUTPUT = ROOT / "results/e1554_spectrum_post_newton_tf32.json"
ORIGINAL = sub._e484_mixed_spectrum_post


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


@torch.no_grad()
def candidate(state, leaf_values, leaf_vectors):
    data, low, high = state
    batch, n, _ = data.shape
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("high")
    try:
        vectors = torch.cat((low @ leaf_vectors[:batch], high @ leaf_vectors[batch:]), dim=-1)
        gram = vectors.mT @ vectors
        gram.mul_(-0.5)
        gram.diagonal(dim1=-2, dim2=-1).add_(1.5)
        vectors = vectors @ gram
        values = torch.cat((leaf_values[:batch], leaf_values[batch:]), dim=-1)
        values, order = values.sort(dim=1)
        vectors = vectors.gather(2, order[:, None, :].expand(-1, n, -1))
        return vectors, values
    finally:
        torch.set_float32_matmul_precision(previous)


@contextmanager
def patched(enabled):
    sub._e484_mixed_spectrum_post = candidate if enabled else ORIGINAL
    try:
        yield
    finally:
        sub._e484_mixed_spectrum_post = ORIGINAL


def matrix(rotation=None):
    declared = 770001 if rotation is None else _combine(770001, rotation)
    return generate_input(640, 512, 2, benchmark_input_seed(declared), "mixed")


@torch.no_grad()
def parent(data, enabled):
    with patched(enabled):
        return sub.custom_kernel(data)


def elapsed(fn):
    begin = torch.cuda.Event(True); end = torch.cuda.Event(True)
    begin.record(); output = fn(); end.record(); end.synchronize(); del output
    return float(begin.elapsed_time(end))


def paired(a, b, pairs=48):
    for _ in range(5): a(); b()
    torch.cuda.synchronize()
    aa, bb, savings = [], [], []
    for index in range(pairs):
        order = (("a", a), ("b", b)) if not index & 1 else (("b", b), ("a", a))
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
    if digest() != EXPECTED: raise RuntimeError(digest())
    actual = matrix()
    rows = []
    rotations = (None, 999, 17, 5907, 99173, 20260703, 1, 2, 3, 42, 123,
                 1729, 65537, 675891, 8675309)
    for rotation in rotations:
        data = actual if rotation is None else matrix(rotation)
        output = parent(data, True)
        row = {"rotation": rotation, "checker": list(check_implementation(data, output))}
        rows.append(row); print(row, flush=True); del data, output
        if not row["checker"][0]: break
    safe = len(rows) == len(rotations) and all(row["checker"][0] for row in rows)
    timing = paired(lambda: parent(actual, False), lambda: parent(actual, True)) if safe else None
    result = {
        "experiment": "E1554 mixed512 spectrum post-Newton TF32",
        "submission_sha256": EXPECTED,
        "checks": rows,
        "timing": timing,
        "decision": "PROMOTION_CANDIDATE" if timing and timing["paired_saving_median_ms"] >= 0.15 and timing["wins"] >= 32 else "NO_GO",
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__": main()
