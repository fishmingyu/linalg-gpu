"""E967: extended rotation screen for each single E965 checkpoint."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from reference import check_implementation
from research import e964_rankdef128_inverse_fp32_gemm as inputs
from research import e965_rankdef128_inverse_checkpoint_schedule as schedule


ROOT = Path(__file__).resolve().parents[1]
EXPECTED_HASH = "bad6f6e3da4ff4d71bbcea4aaf3063f695f78b45429f917bfb1194ecec34e1d4"
OUTPUT = ROOT / "results/e967_rankdef128_single_checkpoint_rotations_bad6f6e3.json"


def source_hash():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def main():
    observed = source_hash()
    if observed != EXPECTED_HASH:
        raise RuntimeError(f"source drift: {observed}")
    rotations = (
        17, 5907, 99173, 20260703, 0, 1, 2, 3,
        7, 15, 42, 123, 1729, 8675309,
    )
    results = {}
    for name, selected in (("first", (0,)), ("second", (1,)), ("third", (2,))):
        rows = []
        for rotation in rotations:
            matrix = inputs.matrix_for(rotation)
            output, fallbacks, calls = schedule.parent(matrix, selected, trace=True)
            checker = list(check_implementation(matrix, output))
            row = {
                "rotation": rotation,
                "checker": checker,
                "full512_fallbacks": fallbacks,
                "cqr128_calls": calls,
            }
            rows.append(row)
            print(name, row, flush=True)
            if not checker[0] or fallbacks or calls != 3:
                break
        results[name] = rows
    robust = [
        name for name, rows in results.items()
        if len(rows) == len(rotations)
        and all(row["checker"][0] and not row["full512_fallbacks"] for row in rows)
    ]
    result = {
        "experiment": "E967 rankdef single inverse checkpoint rotations",
        "submission_sha256": observed,
        "rotations": list(rotations),
        "schedules": results,
        "robust_schedules": robust,
        "decision": "CONTINUE_TIMING" if robust else "NO_GO",
        "submission_sha256_at_finish": source_hash(),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
