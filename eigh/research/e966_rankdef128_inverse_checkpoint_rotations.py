"""E966: rotation gate for E965's second/third rankdef CQR schedule."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from reference import check_implementation
from research import e964_rankdef128_inverse_fp32_gemm as inputs
from research import e965_rankdef128_inverse_checkpoint_schedule as schedule


ROOT = Path(__file__).resolve().parents[1]
EXPECTED_HASH = "bad6f6e3da4ff4d71bbcea4aaf3063f695f78b45429f917bfb1194ecec34e1d4"
OUTPUT = ROOT / "results/e966_rankdef128_inverse_checkpoint_rotations_bad6f6e3.json"


def source_hash():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def main():
    observed = source_hash()
    if observed != EXPECTED_HASH:
        raise RuntimeError(f"source drift: {observed}")
    rows = []
    for rotation in (
        17, 5907, 99173, 20260703, 0, 1, 2, 3,
        7, 15, 42, 123, 1729, 8675309,
    ):
        matrix = inputs.matrix_for(rotation)
        output, fallbacks, calls = schedule.parent(
            matrix, (1, 2), trace=True
        )
        checker = list(check_implementation(matrix, output))
        row = {
            "rotation": rotation,
            "checker": checker,
            "full512_fallbacks": fallbacks,
            "cqr128_calls": calls,
        }
        rows.append(row)
        print(row, flush=True)
        if not checker[0] or fallbacks or calls != 3:
            break
    result = {
        "experiment": "E966 rankdef inverse checkpoint rotation gate",
        "submission_sha256": observed,
        "schedule": [1, 2],
        "rotations": rows,
        "decision": "PROMOTE" if len(rows) == 14 and all(
            row["checker"][0]
            and not row["full512_fallbacks"]
            and row["cqr128_calls"] == 3
            for row in rows
        ) else "NO_GO",
        "submission_sha256_at_finish": source_hash(),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
