"""Formal gate for the best bitwise E549 symmetric-update retile."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from research import b200_e549_symmetric_update_retile as exp


RESULT_PATH = ROOT / "results/b200_e549_symmetric_update_retile_best.json"
CONFIG = (64, 8, 1)


@torch.no_grad()
def main():
    environment = exp.environment()
    actual = exp.matrix_for()
    dense, counts = exp.dense_exact(actual)
    difference = exp.stage_difference(dense, CONFIG)
    stage24 = exp.paired(
        {
            "production": lambda: exp.stage(dense, None),
            "candidate": lambda: exp.stage(dense, CONFIG),
        },
        24,
        "formal_stage",
    )
    actual_checker = exp.checked_parent(actual, CONFIG)
    rotations = []
    if actual_checker[0]:
        for seed in exp.ROTATIONS:
            rotated = exp.matrix_for(seed)
            checker = exp.checked_parent(rotated, CONFIG)
            rotations.append({"global_seed": seed, "checker": checker})
            print(f"rotation={seed} checker={checker}", flush=True)
            del rotated
            exp.assert_hash(f"rotation_{seed}")
    rotations_ok = bool(
        len(rotations) == len(exp.ROTATIONS)
        and all(row["checker"][0] for row in rotations)
    )
    parent32 = None
    if rotations_ok:
        parent32 = exp.paired(
            {
                "production": lambda: exp.parent(actual, None),
                "candidate": lambda: exp.parent(actual, CONFIG),
            },
            32,
            "parent",
        )
    result = {
        "experiment": "B200 E549 symmetric update best retile formal gate",
        "submission_sha256": exp.EXPECTED_HASH,
        "submission_modified": False,
        "environment": environment,
        "actual_counts": counts,
        "config": {"block": 64, "num_warps": 8, "num_stages": 1},
        "stage_difference": difference,
        "stage24": stage24,
        "actual_checker": actual_checker,
        "rotations": rotations,
        "rotations_ok": rotations_ok,
        "parent32": parent32,
        "decision": (
            "GO_RETILE"
            if rotations_ok
            and parent32 is not None
            and parent32["median_paired_saving_ms"] >= 0.2
            else "NO_GO_BELOW_0P2MS_PARENT_GATE"
        ),
        "submission_sha256_at_finish": exp.source_hash(),
    }
    if result["submission_sha256_at_finish"] != exp.EXPECTED_HASH:
        raise RuntimeError("submission.py changed during formal gate")
    RESULT_PATH.write_text(json.dumps(result, indent=2) + "\n")
    print(
        json.dumps(
            {
                "stage24": stage24,
                "actual_checker": actual_checker,
                "rotations_ok": rotations_ok,
                "parent32": parent32,
                "decision": result["decision"],
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
