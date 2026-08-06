"""Required rotations for E997a's numerically valid no-go candidate."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from reference import check_implementation
import research.e997a_dense1024_audit_householder as experiment


OUTPUT = ROOT / "results/e997a_dense1024_householder_rotations_e33fa851.json"


@torch.no_grad()
def main():
    digest = hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()
    if digest != experiment.EXPECTED_SHA:
        raise RuntimeError(f"source drift: {digest}")
    rows = []
    for seed in (17, 5907):
        data = experiment.matrix_for(seed)
        output = experiment.candidate_parent(data)
        checker = list(check_implementation(data, output))
        row = {"global_seed": seed, "checker": checker}
        rows.append(row)
        print(row, flush=True)
        del data, output
    result = {
        "experiment": "E997a dense1024 early-Householder rotations",
        "submission_sha256": digest,
        "all_pass": all(row["checker"][0] for row in rows),
        "rows": rows,
        "source_unchanged": (
            hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()
            == digest
        ),
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
