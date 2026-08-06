"""E973: finish E972 using a no-added-fallback safety criterion."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from reference import check_implementation
from research.e972_mixed512_chebyshev_rotation_gate import matrix_for, parent


ROOT = Path(__file__).resolve().parents[1]
EXPECTED_HASH = "bad6f6e3da4ff4d71bbcea4aaf3063f695f78b45429f917bfb1194ecec34e1d4"
OUTPUT = ROOT / "results/e973_mixed512_chebyshev_extended_bad6f6e3.json"


def source_hash():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def main():
    observed = source_hash()
    if observed != EXPECTED_HASH:
        raise RuntimeError(f"source drift: {observed}")
    rows = []
    for rotation in (2, 3, 7, 15, 42, 123, 1729, 8675309, 271828, 314159):
        matrix = matrix_for(rotation)
        baseline, base_fallbacks = parent(matrix, False)
        output, fallbacks = parent(matrix, True)
        base_checker = list(check_implementation(matrix, baseline))
        checker = list(check_implementation(matrix, output))
        row = {
            "rotation": rotation,
            "base_checker": base_checker,
            "checker": checker,
            "base_full512_fallbacks": base_fallbacks,
            "candidate_full512_fallbacks": fallbacks,
            "no_added_fallback": len(fallbacks) <= len(base_fallbacks),
        }
        rows.append(row)
        print(row, flush=True)
        if not base_checker[0] or not checker[0] or not row["no_added_fallback"]:
            break
    result = {
        "experiment": "E973 mixed512 Chebyshev extended gate",
        "submission_sha256": observed,
        "candidate": "degree32 two_apply_cqr",
        "cases": rows,
        "decision": "PROMOTE" if len(rows) == 10 and all(
            row["base_checker"][0]
            and row["checker"][0]
            and row["no_added_fallback"]
            for row in rows
        ) else "NO_GO",
        "submission_sha256_at_finish": source_hash(),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
