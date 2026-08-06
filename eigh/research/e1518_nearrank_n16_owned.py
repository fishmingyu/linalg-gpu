"""E1518: replace nearrank1024's final system n16 EVD with the owned kernel."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import statistics

import torch

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "7f66a70980ffe2e9b3f1a4206ef12332a6d4f4634e4e49acf803babd9608a400"
OUTPUT = ROOT / "results/e1518_nearrank_n16_owned.json"


def digest() -> str:
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


@torch.no_grad()
def candidate(data: torch.Tensor):
    original = torch.linalg.eigh
    calls = []

    def owned(matrix, *args, **kwargs):
        calls.append(list(matrix.shape))
        if matrix.shape[-2:] == (16, 16):
            vectors, values = sub._e951_n16_eigh(matrix)
            return values, vectors
        return original(matrix, *args, **kwargs)

    torch.linalg.eigh = owned
    try:
        output = sub.custom_kernel(data)
    finally:
        torch.linalg.eigh = original
    return output, calls


def paired(data, pairs=32):
    a, b, savings = [], [], []
    for _ in range(5):
        sub.custom_kernel(data); candidate(data)
    torch.cuda.synchronize()
    for index in range(pairs):
        first = (lambda: sub.custom_kernel(data)) if index % 2 == 0 else (lambda: candidate(data)[0])
        second = (lambda: candidate(data)[0]) if index % 2 == 0 else (lambda: sub.custom_kernel(data))
        e0 = torch.cuda.Event(enable_timing=True)
        e1 = torch.cuda.Event(enable_timing=True)
        e2 = torch.cuda.Event(enable_timing=True)
        e0.record(); first(); e1.record(); second(); e2.record(); e2.synchronize()
        x, y = float(e0.elapsed_time(e1)), float(e1.elapsed_time(e2))
        av, bv = (x, y) if index % 2 == 0 else (y, x)
        a.append(av); b.append(bv); savings.append(av - bv)
    return {
        "base_median_ms": statistics.median(a),
        "candidate_median_ms": statistics.median(b),
        "paired_saving_median_ms": statistics.median(savings),
        "wins": sum(x > 0 for x in savings),
        "pairs": pairs,
    }


@torch.no_grad()
def main():
    if digest() != EXPECTED:
        raise RuntimeError(digest())
    rows = []
    seeds = [benchmark_input_seed(770005), 17, 5907, 99173, 20260703,
             1, 2, 3, 314159]
    actual = None
    for seed in seeds:
        data = generate_input(60, 1024, 0, seed, "nearrank")
        if actual is None:
            actual = data
        output, calls = candidate(data)
        torch.cuda.synchronize()
        row = {
            "seed": seed,
            "checker": list(check_implementation(data, output)),
            "eigh_calls": calls,
        }
        rows.append(row)
        print(row, flush=True)
    timing = paired(actual, pairs=40)
    result = {
        "experiment": "E1518 nearrank owned n16 Rayleigh EVD",
        "submission_sha256": EXPECTED,
        "checks": rows,
        "timing": timing,
        "decision": (
            "PROMOTION_CANDIDATE"
            if all(row["checker"][0] for row in rows)
            and timing["paired_saving_median_ms"] >= 0.03
            and timing["wins"] >= 28
            else "NO_GO"
        ),
        "submission_sha256_at_finish": digest(),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
