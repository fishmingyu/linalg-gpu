"""E1443: expanded seed/batch fuzz for root-range10 plus owned boundary."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import torch

import submission as sub
from reference import check_implementation, generate_input
from research import e1393_exact31_dense_owned_refresh as screen
from research import e1395_exact31_deeper_sign as owned
from research.e1437_band_root_range_depth import candidate_policy
from research.e1442_band_child_boundary_ablation import boundary_mode


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = screen.EXPECTED
OUTPUT = ROOT / "results/e1443_band_range10_fuzz.json"
ORIGINAL_FAST_LEAF = sub._e507_dense1024_leaf_eigh_skip_newton


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


@torch.no_grad()
def main():
    if digest() != EXPECTED:
        raise RuntimeError(digest())
    batches = (1, 4, 11, 16)
    seeds = (17, 5907, 42417, 99173, 314159, 104729, 999983, 20260703)
    sub._e507_dense1024_leaf_eigh_skip_newton = sub._dense1024_leaf_eigh
    rows = []
    try:
        for batch in batches:
            for seed in seeds:
                actual_seed = seed + 1009 * batch
                data = generate_input(batch, 1024, 2, actual_seed, "band")
                captures = []
                try:
                    with boundary_mode("owned"), candidate_policy(10, captures):
                        output = owned.candidate(data, 20, 22, False)
                    checker = list(check_implementation(data, output))
                    error = None
                except Exception as caught:
                    torch.cuda.synchronize()
                    checker = [False, "exception"]
                    error = repr(caught)
                row = {
                    "batch": batch,
                    "seed": actual_seed,
                    "checker": checker,
                    "root_cross_max": (
                        max(captures[0]["cross_row_l1_relative"])
                        if captures else None
                    ),
                    "child_cross_max": (
                        max(captures[1]["cross_row_l1_relative"])
                        if len(captures) > 1 else None
                    ),
                    "error": error,
                }
                rows.append(row)
                print(json.dumps(row, indent=2), flush=True)
    finally:
        sub._e507_dense1024_leaf_eigh_skip_newton = ORIGINAL_FAST_LEAF
    result = {
        "experiment": "E1443 band root-range10 expanded fuzz",
        "submission_sha256": EXPECTED,
        "passed": sum(bool(row["checker"][0]) for row in rows),
        "total": len(rows),
        "cases": rows,
        "submission_sha256_at_finish": digest(),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
