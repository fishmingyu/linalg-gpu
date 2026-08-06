"""E1552: expanded mixed512 fuzz for route-local TF32 pooled-leaf Newton."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import torch

import submission as sub
from reference import check_implementation
from research import e1551_mixed512_leaf_newton_ablation as trial


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "1847d6afd19e43bd9f579cc7b8f42425c60ac37dc019bed7121fcad71f2ff930"
OUTPUT = ROOT / "results/e1552_mixed512_leaf_newton_tf32_fuzz.json"
ROTATIONS = (1729, 65537, 675891, 8675309, 271828, 314159, 7, 11, 29, 73, 257, 4099)


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


@torch.no_grad()
def main():
    if digest() != EXPECTED:
        raise RuntimeError(digest())
    rows = []
    for rotation in ROTATIONS:
        data = trial.matrix(rotation)
        calls = []
        original = torch.linalg.eigh

        def tracked(matrix, *args, **kwargs):
            calls.append(list(matrix.shape))
            return original(matrix, *args, **kwargs)

        torch.linalg.eigh = tracked
        try:
            output = trial.parent(data, True)
            torch.cuda.synchronize()
        finally:
            torch.linalg.eigh = original
        row = {
            "rotation": rotation,
            "checker": list(check_implementation(data, output)),
            "exact_calls": calls,
        }
        rows.append(row)
        print(row, flush=True)
        del data, output
    result = {
        "experiment": "E1552 expanded mixed512 TF32 leaf-Newton fuzz",
        "submission_sha256": EXPECTED,
        "rows": rows,
        "passed": sum(row["checker"][0] for row in rows),
        "total": len(rows),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
