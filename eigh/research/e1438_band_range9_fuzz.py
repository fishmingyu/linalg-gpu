"""E1438: seed/batch fuzz the root-range=9 band repair."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import torch

import submission as sub
from reference import check_implementation, generate_input
from research import e1393_exact31_dense_owned_refresh as screen
from research import e1395_exact31_deeper_sign as owned
from research.e1411_rankdef_boundary_diagnostic import identity_boundary
from research.e1437_band_root_range_depth import candidate_policy


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = screen.EXPECTED
OUTPUT = ROOT / "results/e1438_band_range9_fuzz.json"
ORIGINAL_FAST_LEAF = sub._e507_dense1024_leaf_eigh_skip_newton
ORIGINAL_BOUNDARY = sub._e204_rankdef_n96_eigh


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


@torch.no_grad()
def main():
    if digest() != EXPECTED:
        raise RuntimeError(digest())
    batches = (1, 4, 11, 16)
    seeds = (17, 5907, 99173, 20260703)
    sub._e507_dense1024_leaf_eigh_skip_newton = sub._dense1024_leaf_eigh
    sub._e204_rankdef_n96_eigh = identity_boundary
    rows = []
    try:
        for batch in batches:
            for seed in seeds:
                actual_seed = seed + 1009 * batch
                data = generate_input(batch, 1024, 2, actual_seed, "band")
                captures = []
                try:
                    with candidate_policy(9, captures):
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
                    "error": error,
                }
                rows.append(row)
                print(json.dumps(row, indent=2), flush=True)
    finally:
        sub._e204_rankdef_n96_eigh = ORIGINAL_BOUNDARY
        sub._e507_dense1024_leaf_eigh_skip_newton = ORIGINAL_FAST_LEAF
    result = {
        "experiment": "E1438 band root-range9 fuzz",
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
