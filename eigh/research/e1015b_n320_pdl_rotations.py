"""Broad mixed512 rotation audit for the fenced E1015b PDL pipeline."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import torch

import submission as sub
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research import e1015_n320_pdl_pipeline as pdl


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "78da4b49761c2932a627ba4a5940ad842dff1906a45e0faa5b317443f8f8eb4a"
OUTPUT = ROOT / "results/e1015b_n320_pdl_rotations_78da4b49.json"
ROTATIONS = (
    17,
    5907,
    99173,
    20260703,
    3,
    42,
    123,
    1729,
    271828,
    314159,
    8675309,
    104729,
)


def digest() -> str:
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


@torch.no_grad()
def main():
    if digest() != EXPECTED:
        raise RuntimeError(f"source drift: {digest()}")
    original_eigh = torch.linalg.eigh
    rows = []
    for rotation in ROTATIONS:
        declared = _combine(770001, rotation)
        data = generate_input(
            640, 512, 2, benchmark_input_seed(declared), "mixed"
        )
        exact = {"calls": 0, "rows": 0}

        def tracked_eigh(value, *args, **kwargs):
            if value.ndim == 3 and value.shape[-2:] == (512, 512):
                exact["calls"] += 1
                exact["rows"] += int(value.shape[0])
            return original_eigh(value, *args, **kwargs)

        torch.linalg.eigh = tracked_eigh
        try:
            output = pdl.parent(data, True)
        finally:
            torch.linalg.eigh = original_eigh
        torch.cuda.synchronize()
        checker = list(check_implementation(data, output))
        finite = bool(
            torch.isfinite(output[0]).all().item()
            and torch.isfinite(output[1]).all().item()
        )
        rows.append(
            {
                "rotation": rotation,
                "declared_seed": declared,
                "checker": checker,
                "finite": finite,
                "exact": exact,
                "passed": bool(checker[0] and finite),
            }
        )
        del data, output

    result = {
        "experiment": "E1015b fenced n320 PDL mixed512 rotations",
        "submission_sha256": digest(),
        "default_queue_only": True,
        "rows": rows,
        "summary": {
            "rotations": len(rows),
            "passed": sum(row["passed"] for row in rows),
            "exact_rows_total": sum(row["exact"]["rows"] for row in rows),
            "all_passed": all(row["passed"] for row in rows),
        },
        "submission_sha256_at_finish": digest(),
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
