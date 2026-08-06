"""Rotation audit for the E799 LAPACK-even child pointwise fusion."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import submission as sub
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed


EXPECTED_HASH = "dcd38413796f1a403f82d9e0ee22d00d166b3ff25d9b714a1f20d7c5e7e448df"
OUTPUT = ROOT / "results/e799_lapack_child_fuzz.json"


def source_hash() -> str:
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


@torch.no_grad()
def main() -> None:
    if source_hash() != EXPECTED_HASH:
        raise RuntimeError(f"source drift: {source_hash()}")
    rows = []
    for rotation in (None, 17, 5907, 99173, 20260703, 271828, 314159):
        declared = 780001 if rotation is None else _combine(780001, rotation)
        data = generate_input(
            640,
            512,
            0,
            benchmark_input_seed(declared),
            "lapack_dense_even_spectrum",
        )
        checker = list(check_implementation(data, sub.custom_kernel(data)))
        row = {"rotation": rotation, "declared_seed": declared, "checker": checker}
        rows.append(row)
        print(json.dumps(row, sort_keys=True), flush=True)
    result = {
        "experiment": "E799 LAPACK child rotation audit",
        "submission_sha256": EXPECTED_HASH,
        "passed": sum(row["checker"][0] for row in rows),
        "total": len(rows),
        "rows": rows,
        "submission_sha256_at_finish": source_hash(),
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    if result["passed"] != result["total"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
