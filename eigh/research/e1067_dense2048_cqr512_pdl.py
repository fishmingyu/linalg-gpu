"""E1067: apply the bitwise E1065 CQR512 PDL DAG to dense2048."""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import statistics

import torch

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.e1065_cqr512_l10_y0_pdl import cqr_candidate
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "3e216664bd27f3109e14bbc0d2aec2879be2702a13054fcb4ec5cefb781e93a9"
OUTPUT = ROOT / "results/e1067_dense2048_cqr512_pdl.json"
ORIGINAL = sub._e084_cholesky_orthonormalize512


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


@contextmanager
def patched(candidate):
    sub._e084_cholesky_orthonormalize512 = cqr_candidate if candidate else ORIGINAL
    try:
        yield
    finally:
        sub._e084_cholesky_orthonormalize512 = ORIGINAL


def elapsed(function):
    clear_l2_cache()
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    begin.record(); output = function(); end.record(); end.synchronize()
    value = float(begin.elapsed_time(end)); del output
    return value


def paired(old, new, pairs=20):
    old(); new(); new(); old(); torch.cuda.synchronize()
    rows = []
    for index in range(pairs):
        order = (("old", old), ("new", new))
        if index & 1:
            order = tuple(reversed(order))
        row = {}
        for name, function in order:
            row[name] = elapsed(function)
        rows.append(row)
    savings = [row["old"] - row["new"] for row in rows]
    return {
        "old_median_ms": statistics.median(row["old"] for row in rows),
        "new_median_ms": statistics.median(row["new"] for row in rows),
        "paired_saving_median_ms": statistics.median(savings),
        "wins": sum(value > 0 for value in savings),
        "rows": rows,
    }


@torch.no_grad()
def main():
    if digest() != EXPECTED:
        raise RuntimeError(digest())
    data = generate_input(8, 2048, 1, benchmark_input_seed(224466), "dense")

    def parent(candidate):
        with patched(candidate):
            return sub.custom_kernel(data)

    baseline = parent(False)
    candidate = parent(True)
    result = {
        "experiment": "E1067 dense2048 CQR512 PDL",
        "submission_sha256": EXPECTED,
        "baseline_checker": list(check_implementation(data, baseline)),
        "candidate_checker": list(check_implementation(data, candidate)),
        "q_bitwise_equal": bool(torch.equal(baseline[0], candidate[0])),
        "l_bitwise_equal": bool(torch.equal(baseline[1], candidate[1])),
        "parent": paired(lambda: parent(False), lambda: parent(True)),
        "submission_sha256_at_finish": digest(),
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
