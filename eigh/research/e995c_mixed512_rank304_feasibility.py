"""E995c mathematical rank304 screen with an exact projected eigensolve."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import torch

from reference import check_implementation
from research import e995c_mixed512_adaptive_rank312 as base


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results/e995c_mixed512_rank304_feasibility_e33fa851.json"


@torch.no_grad()
def exact_leaf(matrix):
    values, vectors = torch.linalg.eigh(matrix)
    return vectors, values


@torch.no_grad()
def main():
    digest = hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()
    if digest != base.EXPECTED:
        raise RuntimeError(f"source drift: {digest}")
    data = base.mixed()
    unified = base.capture_unified(data)
    old_rank = base.RANK
    old_leaf = base.rank312.owned
    base.RANK = 304
    base.rank312.owned = exact_leaf
    try:
        output = base.candidate(unified, diagnose=True)
        checker = list(check_implementation(unified, output))
        risk = base._LAST_RISK
        result = {
            "experiment": "E995c rank304 exact-leaf feasibility",
            "submission_sha256": digest,
            "checker": checker,
            "tail_risk": {
                "min": float(risk.amin().item()),
                "median": float(risk.median().item()),
                "max": float(risk.amax().item()),
                "above_0_90": int((risk > 0.90).sum().item()),
                "above_0_95": int((risk > 0.95).sum().item()),
                "above_1_00": int((risk > 1.00).sum().item()),
            },
            "decision": "CONTINUE" if checker[0] else "NO_GO_CORRECTNESS",
            "submission_modified": False,
        }
    finally:
        base.rank312.owned = old_leaf
        base.RANK = old_rank
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
