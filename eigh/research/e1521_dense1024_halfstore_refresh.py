"""E1521: reassess the n256 FP16 shared-triangle reducer at the 7.5-ms gate."""

from __future__ import annotations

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
EXPECTED = "7faafc643914d325331012ecb0f29627b24a93463df5e7101461f7062747899f"
OUTPUT = ROOT / "results/e1521_dense1024_halfstore_refresh.json"


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


@torch.no_grad()
def run(data, use_candidate):
    calls = []
    original = torch.linalg.eigh

    def tracked(matrix, *args, **kwargs):
        calls.append(list(matrix.shape))
        return original(matrix, *args, **kwargs)

    torch.linalg.eigh = tracked
    try:
        output = halfstore.parent(data, use_candidate)
        torch.cuda.synchronize()
    finally:
        torch.linalg.eigh = original
    return output, calls


def paired(data, pairs=40):
    a, b, savings = [], [], []
    for _ in range(6):
        halfstore.parent(data, False); halfstore.parent(data, True)
    torch.cuda.synchronize()
    for index in range(pairs):
        order = (False, True) if index % 2 == 0 else (True, False)
        local = {}
        for mode in order:
            begin = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            begin.record(); halfstore.parent(data, mode); end.record(); end.synchronize()
            local[mode] = float(begin.elapsed_time(end))
        a.append(local[False]); b.append(local[True])
        savings.append(local[False] - local[True])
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
    halfstore.candidate_kernel()
    checks = []
    actual = None
    rotations = (None, 17, 5907, 99173, 20260703, 1, 2, 3, 271828, 314159)
    for cond in (1, 2, 4):
        for rotation in rotations if cond == 2 else rotations[:4]:
            declared = 75342 if rotation is None else _combine(75342, rotation)
            data = generate_input(
                60, 1024, cond, benchmark_input_seed(declared), "dense"
            )
            if cond == 2 and rotation is None:
                actual = data
            production, production_calls = run(data, False)
            candidate, candidate_calls = run(data, True)
            row = {
                "cond": cond,
                "rotation": rotation,
                "production_checker": list(check_implementation(data, production)),
                "candidate_checker": list(check_implementation(data, candidate)),
                "production_exact_calls": production_calls,
                "candidate_exact_calls": candidate_calls,
            }
            checks.append(row)
            print(row, flush=True)
    timing = paired(actual)
    safe = all(
        row["candidate_checker"][0]
        and row["production_exact_calls"] == row["candidate_exact_calls"]
        for row in checks
    )
    result = {
        "experiment": "E1521 dense1024 FP16 shared triangle refresh",
        "submission_sha256": EXPECTED,
        "checks": checks,
        "timing": timing,
        "decision": (
            "PROMOTION_CANDIDATE"
            if safe and timing["paired_saving_median_ms"] >= 0.08
            and timing["wins"] >= 28 else "NO_GO"
        ),
        "submission_sha256_at_finish": digest(),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
