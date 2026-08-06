"""E1213: eight-rotation audit of the E1212 lower-only n512 chase."""

import hashlib
import json
from pathlib import Path

import torch

from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research import e1212_mixed512_lower_authoritative as experiment


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = experiment.EXPECTED
OUTPUT = ROOT / "results/e1213_mixed512_lower_rotations.json"
ROTATIONS = (17, 5907, 99173, 20260703, 3, 42, 123, 1729)


@torch.no_grad()
def main():
    digest = hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()
    if digest != EXPECTED:
        raise RuntimeError(digest)
    rows = []
    for rotation in ROTATIONS:
        declared = _combine(770001, rotation)
        data = generate_input(
            640, 512, 2, benchmark_input_seed(declared), "mixed"
        )
        output = experiment.parent(data, True)
        rows.append(
            {
                "rotation": rotation,
                "declared_seed": declared,
                "checker": list(check_implementation(data, output)),
            }
        )
        print(rotation, rows[-1]["checker"][0], flush=True)
    result = {
        "experiment": "E1213 mixed512 lower-only rotations",
        "submission_sha256": EXPECTED,
        "rows": rows,
        "passed": sum(row["checker"][0] for row in rows),
        "total": len(rows),
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
