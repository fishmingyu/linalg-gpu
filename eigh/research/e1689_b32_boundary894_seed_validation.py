"""E1689: focused mixed1024 seed validation for E1688 boundary 894."""

from __future__ import annotations

from eval import _combine
import hashlib
import json
from pathlib import Path

import torch

from reference import check_implementation, generate_input
from research import e1688_b32_extended_diamond_boundary as candidate
from research.benchmark_inputs import benchmark_input_seed


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "48ef40fc41ee5eb8101c4b693cc079a0bb7bb7e6770a0a0295e1145aedfa6198"
OUTPUT = ROOT / "results/e1689_b32_boundary894_seed_validation.json"
BOUNDARY = 894
ROTATIONS = (17, 5907, 99173, 20260703, 1, 3, 42, 1234, 7777, 31337, 99991, 20260706)


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


@torch.no_grad()
def main():
    if digest() != EXPECTED:
        raise RuntimeError(f"source drift: {digest()}")
    rows = []
    for rotation in ROTATIONS:
        declared = _combine(770002, rotation)
        data = generate_input(
            60, 1024, 2, benchmark_input_seed(declared), "mixed"
        )
        try:
            output = candidate.parent(data, BOUNDARY)
            checker = list(check_implementation(data, output))
        except Exception as exc:
            checker = [False, f"{type(exc).__name__}: {exc}"]
        row = {"rotation": rotation, "checker": checker}
        rows.append(row)
        print(row, flush=True)
    result = {
        "experiment": "E1689 B32 boundary894 seed validation",
        "submission_sha256": digest(),
        "default_queue_only": True,
        "boundary": BOUNDARY,
        "rows": rows,
        "passed": sum(row["checker"][0] for row in rows),
        "total": len(rows),
        "decision": "CONTINUE" if all(row["checker"][0] for row in rows) else "NO_GO",
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
