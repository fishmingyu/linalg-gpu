"""E1527: refresh E1221's thin root QR against the current 7.62-ms source."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import torch

from reference import check_implementation
from research import e1221_lapack_root_thin_qr as exp
from research.e1057_b32_publish_barrier import paired


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "dc3facc1e5d6b14761c3f8bced2540b43970f2429eaf3795ea628fa0d26f27b4"
OUTPUT = ROOT / "results/e1527_lapack_thin_qr_refresh.json"


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


@torch.no_grad()
def audited(data, enabled):
    calls = []
    original = torch.linalg.eigh

    def tracked(matrix, *args, **kwargs):
        calls.append(list(matrix.shape))
        return original(matrix, *args, **kwargs)

    torch.linalg.eigh = tracked
    try:
        output, local = exp.parent(data, enabled, audit=True)
        torch.cuda.synchronize()
    finally:
        torch.linalg.eigh = original
    return output, local, calls


@torch.no_grad()
def main():
    if digest() != EXPECTED:
        raise RuntimeError(digest())
    actual = exp.matrix()
    root, kwargs = exp.capture_root(actual)
    stage = paired(
        lambda: exp.ORIGINAL_CQR(root, **kwargs),
        lambda: exp.thin_qr(root.contiguous()),
        40,
    )
    audits = []
    for rotation in (None, 17, 5907, 99173, 20260703, 1, 2, 3, 42, 123, 1729, 271828, 314159):
        data = actual if rotation is None else exp.matrix(rotation)
        production, production_local, production_calls = audited(data, False)
        candidate, candidate_local, candidate_calls = audited(data, True)
        row = {
            "rotation": rotation,
            "production_checker": list(check_implementation(data, production)),
            "candidate_checker": list(check_implementation(data, candidate)),
            "production_fallback_rows": production_local["fallback_rows"],
            "candidate_fallback_rows": candidate_local["fallback_rows"],
            "production_exact_calls": production_calls,
            "candidate_exact_calls": candidate_calls,
        }
        audits.append(row)
        print(row, flush=True)
    safe = all(
        row["candidate_checker"][0]
        and row["production_fallback_rows"] == row["candidate_fallback_rows"]
        and row["production_exact_calls"] == row["candidate_exact_calls"]
        for row in audits
    )
    parent_timing = paired(
        lambda: exp.parent(actual, False)[0],
        lambda: exp.parent(actual, True)[0],
        56,
    ) if safe else None
    result = {
        "experiment": "E1527 current LAPACK root thin QR",
        "submission_sha256": EXPECTED,
        "stage_timing": stage,
        "audits": audits,
        "parent_timing": parent_timing,
        "decision": "PROMOTION_CANDIDATE" if (
            parent_timing is not None
            and parent_timing["paired_saving_median_ms"] >= 0.20
            and parent_timing["wins"] >= 38
        ) else "NO_GO",
        "submission_sha256_at_finish": digest(),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
