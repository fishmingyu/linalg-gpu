"""Final E857 non-adjacent child CQR skip02 audit."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from research import e857_nearrank_child_cqr_followup as follow
from research import e857_nearrank_child_cqr_skip as exp


OUTPUT = ROOT / "results/e857_nearrank_skip02_followup_d7692a21.json"


@torch.no_grad()
def main():
    torch.cuda.set_device(0)
    start = exp.environment("skip02_start")
    rotations, safe = follow.rotation_audit("skip02")
    parent = exp.paired(exp.matrix(), "skip02", 16) if safe else None
    result = {
        "experiment": "E857 final skip02 audit",
        "measurement_hash": exp.EXPECTED_HASH,
        "environment_start": start,
        "rotations": rotations,
        "rotations_safe": safe,
        "parent": parent,
        "gate_ms": 0.75,
        "decision": (
            "GO"
            if safe
            and parent is not None
            and parent["median_paired_saving_ms"] >= 0.75
            else "NO_GO"
        ),
        "production_modified": False,
        "environment_finish": exp.environment("skip02_finish"),
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
