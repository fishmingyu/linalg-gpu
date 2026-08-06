"""E989d: broad guarded audit for rankdef CQR128 inverse-GEMM checkpoints.

Unlike E966/E967, an exact fallback is not itself a failure: the strengthened
E953 outer certificate is authoritative.  Promotion requires every rotated
parent to pass and every numerically changed unsafe row to be repaired.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from reference import check_implementation
from research import e964_rankdef128_inverse_fp32_gemm as inputs
from research import e965_rankdef128_inverse_checkpoint_schedule as schedule


EXPECTED_HASH = "bad6f6e3da4ff4d71bbcea4aaf3063f695f78b45429f917bfb1194ecec34e1d4"
OUTPUT = ROOT / "results/e989d_rankdef_inverse_guarded_audit_bad6f6e3.json"
ROTATIONS = (
    0, 1, 2, 3, 4, 5, 7, 11, 15, 17, 23, 31, 42, 60, 99, 123,
    255, 511, 999, 1729, 4096, 5907, 8675, 65537, 99173, 314159,
    424242, 8675309, 15485863, 20260703,
)


def source_hash():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


@torch.no_grad()
def main():
    digest = source_hash()
    if digest != EXPECTED_HASH:
        raise RuntimeError(f"source drift: {digest}")
    rows = []
    for rotation in ROTATIONS:
        matrix = inputs.matrix_for(rotation)
        output, fallbacks, calls = schedule.parent(
            matrix, (1, 2), trace=True
        )
        checker = list(check_implementation(matrix, output))
        row = {
            "rotation": rotation,
            "checker": checker,
            "full512_fallbacks": fallbacks,
            "fallback_rows": sum(shape[0] for shape in fallbacks),
            "cqr128_calls": calls,
            "finite": bool(
                torch.isfinite(output[0]).all()
                and torch.isfinite(output[1]).all()
            ),
        }
        rows.append(row)
        print(row, flush=True)
        if not checker[0] or not row["finite"] or calls != 3:
            break
    all_safe = len(rows) == len(ROTATIONS) and all(
        row["checker"][0] and row["finite"] and row["cqr128_calls"] == 3
        for row in rows
    )
    result = {
        "experiment": "E989d guarded rankdef inverse checkpoints",
        "submission_sha256": digest,
        "schedule": [1, 2],
        "rotations": rows,
        "all_safe": all_safe,
        "rotations_with_fallback": sum(bool(row["full512_fallbacks"]) for row in rows),
        "total_fallback_rows": sum(row["fallback_rows"] for row in rows),
        "decision": "GUARDED_PROMOTION_CANDIDATE" if all_safe else "NO_GO",
        "submission_sha256_at_finish": source_hash(),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
