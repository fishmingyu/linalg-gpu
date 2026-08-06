"""E1167 route-local rotation audit for both shared-certificate callers."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import torch

import submission as sub
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "70ce89b15a6a7f8511aa28d46b7259cb94660c1a991b3a814a34e886927291c8"
OUTPUT = ROOT / "results/e1167_shared_certificate_rotations.json"
ROTATIONS = (17, 5907, 99173, 20260703, 3, 42, 123, 1729)
ROUTES = (
    ("nearrank1024", 770005, "nearrank"),
    ("geometric1024", 780007, "lapack_dense_geometric_spectrum"),
)


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


@torch.no_grad()
def main():
    if digest() != EXPECTED:
        raise RuntimeError(digest())
    rows = []
    for route, seed, case in ROUTES:
        for rotation in ROTATIONS:
            declared = _combine(seed, rotation)
            data = generate_input(
                60,
                1024,
                0,
                benchmark_input_seed(declared),
                case,
            )
            output = sub.custom_kernel(data)
            checker = list(check_implementation(data, output))
            del output, data
            row = {
                "route": route,
                "rotation": rotation,
                "checker": checker,
            }
            rows.append(row)
            print(route, rotation, checker, flush=True)
    result = {
        "experiment": "E1167 shared certificate route rotations",
        "submission_sha256": EXPECTED,
        "passed": sum(bool(row["checker"][0]) for row in rows),
        "total": len(rows),
        "rows": rows,
        "submission_sha256_at_finish": digest(),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"passed": result["passed"], "total": result["total"]}))


if __name__ == "__main__":
    main()
