"""Single-call fallback/call-signature diagnostic for E840."""

from __future__ import annotations

import contextlib
import json
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from research import e840_lapack_direct256_level_collapse as e840
from reference import check_implementation


sub = e840.sub
OUTPUT = e840.ROOT / "results/e840_lapack_direct256_fallback_diag.json"
ORIGINAL_SAFE = sub._lapack_even_safe_solver
ORIGINAL_E208 = sub._e208_dense1024_leaf_eigh
ORIGINAL_E196 = sub._e196_lapack_n128_leaf_eigh


@torch.no_grad()
def audit(data, candidate):
    calls = {"safe": [], "e208": [], "e196": []}

    def safe(matrix):
        calls["safe"].append(list(matrix.shape))
        return ORIGINAL_SAFE(matrix)

    def e208(matrix, **kwargs):
        calls["e208"].append(
            {"shape": list(matrix.shape), "kwargs": dict(kwargs)}
        )
        return ORIGINAL_E208(matrix, **kwargs)

    def e196(matrix):
        calls["e196"].append(list(matrix.shape))
        return ORIGINAL_E196(matrix)

    sub._lapack_even_safe_solver = safe
    sub._e208_dense1024_leaf_eigh = e208
    if not candidate:
        sub._e196_lapack_n128_leaf_eigh = e196
    try:
        if candidate:
            with e840.patched_direct(True):
                output = sub.custom_kernel(data)
        else:
            output = sub.custom_kernel(data)
        torch.cuda.synchronize()
    finally:
        sub._lapack_even_safe_solver = ORIGINAL_SAFE
        sub._e208_dense1024_leaf_eigh = ORIGINAL_E208
        sub._e196_lapack_n128_leaf_eigh = ORIGINAL_E196
    return {
        "checker": list(check_implementation(data, output)),
        "calls": calls,
    }


@torch.no_grad()
def main():
    start = e840.lock.environment("e840_diag_start")
    data = e840.matrix_for()
    result = {
        "experiment": "E840 direct256 fallback signature",
        "measurement_hash": e840.EXPECTED_HASH,
        "production": audit(data, False),
        "candidate": audit(data, True),
        "environment_start": start,
        "environment_finish": e840.lock.environment("e840_diag_finish"),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
