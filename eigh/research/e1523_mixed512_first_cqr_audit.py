"""E1523: fallback-parity and 64-pair audit for E1522 skip192-first."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import torch

from reference import check_implementation
from research import e1522_mixed512_first_cqr_delete as exp


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = exp.EXPECTED
OUTPUT = ROOT / "results/e1523_mixed512_first_cqr_audit.json"
CONFIG = exp.CONFIGS["skip192_first"]


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


@torch.no_grad()
def audited(data, config):
    calls = []
    original = torch.linalg.eigh

    def tracked(matrix, *args, **kwargs):
        calls.append(list(matrix.shape))
        return original(matrix, *args, **kwargs)

    torch.linalg.eigh = tracked
    try:
        output = exp.parent(data, config)
        torch.cuda.synchronize()
    finally:
        torch.linalg.eigh = original
    return output, calls


@torch.no_grad()
def main():
    if digest() != EXPECTED:
        raise RuntimeError(digest())
    audits = []
    actual = None
    for rotation in (None, 17, 5907, 99173, 20260703, 1, 2, 3, 271828, 314159):
        data = exp.mixed(rotation)
        if rotation is None:
            actual = data
        production, production_calls = audited(data, (False, False))
        candidate, candidate_calls = audited(data, CONFIG)
        row = {
            "rotation": rotation,
            "production_checker": list(check_implementation(data, production)),
            "candidate_checker": list(check_implementation(data, candidate)),
            "production_exact_calls": production_calls,
            "candidate_exact_calls": candidate_calls,
        }
        audits.append(row)
        print(row, flush=True)
    timing = exp.paired(
        lambda: exp.parent(actual, (False, False)),
        lambda: exp.parent(actual, CONFIG),
        64,
    )
    safe = all(
        row["candidate_checker"][0]
        and row["production_exact_calls"] == row["candidate_exact_calls"]
        for row in audits
    )
    result = {
        "experiment": "E1523 mixed512 first CQR audit",
        "submission_sha256": EXPECTED,
        "audits": audits,
        "timing": timing,
        "decision": "PROMOTION_CANDIDATE" if (
            safe and timing["paired_saving_median_ms"] >= 0.15
            and timing["wins"] >= 42
        ) else "NO_GO",
        "submission_sha256_at_finish": digest(),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
