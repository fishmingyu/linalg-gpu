"""Stable same-process retest of the E992b mixed1024 one-pack candidate."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import statistics

import torch

from research import e992b_mixed1024_single_pack_scatter as exp
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results/e992b_mixed1024_single_pack_retest_74d6b9f3.json"


def elapsed(function):
    clear_l2_cache()
    begin, end = torch.cuda.Event(True), torch.cuda.Event(True)
    begin.record(); output = function(); end.record(); end.synchronize()
    value = float(begin.elapsed_time(end)); del output
    return value


@torch.no_grad()
def main():
    digest = hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()
    if digest != exp.EXPECTED_HASH:
        raise RuntimeError(f"source drift: {digest}")
    data = exp.matrix()
    # Compile, populate allocator caches, and reach the steady thermal state.
    for _ in range(4):
        exp.parent(data, False); exp.parent(data, True)
    torch.cuda.synchronize()
    baseline, candidate, savings = [], [], []
    for pair in range(40):
        order = (False, True) if pair % 2 == 0 else (True, False)
        row = {}
        for use_candidate in order:
            value = elapsed(lambda c=use_candidate: exp.parent(data, c))
            row[use_candidate] = value
            (candidate if use_candidate else baseline).append(value)
        savings.append(row[False] - row[True])
        print(
            f"pair={pair + 1:02d}/40 production={row[False]:.6f} "
            f"candidate={row[True]:.6f} save={savings[-1]:+.6f}",
            flush=True,
        )
    result = {
        "experiment": "E992b mixed1024 one-pack steady retest",
        "submission_sha256": digest,
        "pairs": 40,
        "production_median_ms": statistics.median(baseline),
        "candidate_median_ms": statistics.median(candidate),
        "paired_saving_median_ms": statistics.median(savings),
        "wins": sum(value > 0 for value in savings),
        "production_samples_ms": baseline,
        "candidate_samples_ms": candidate,
        "paired_savings_ms": savings,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
