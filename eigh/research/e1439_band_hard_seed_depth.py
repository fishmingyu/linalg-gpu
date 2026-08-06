"""E1439: depth matrix for the three E1438 hard band seeds."""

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
OUTPUT = ROOT / "results/e1439_band_hard_seed_depth.json"
ORIGINAL_FAST_LEAF = sub._e507_dense1024_leaf_eigh_skip_newton
ORIGINAL_BOUNDARY = sub._e204_rankdef_n96_eigh


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


@torch.no_grad()
def main():
    if digest() != EXPECTED:
        raise RuntimeError(digest())
    cases = ((4, 9943), (11, 17006), (16, 22051), (16, 20276847))
    sub._e507_dense1024_leaf_eigh_skip_newton = sub._dense1024_leaf_eigh
    sub._e204_rankdef_n96_eigh = identity_boundary
    rows = []
    try:
        for batch, seed in cases:
            data = generate_input(batch, 1024, 2, seed, "band")
            for root_range in (9, 10, 12, 15):
                captures = []
                try:
                    with candidate_policy(root_range, captures):
                        output = owned.candidate(data, 20, 22, False)
                    checker = list(check_implementation(data, output))
                    failed_rows = []
                    for index in range(batch):
                        if not check_implementation(
                            data[index:index + 1],
                            (output[0][index:index + 1],
                             output[1][index:index + 1]),
                        )[0]:
                            failed_rows.append(index)
                    error = None
                except Exception as caught:
                    torch.cuda.synchronize()
                    checker = [False, "exception"]
                    failed_rows = []
                    error = repr(caught)
                row = {
                    "batch": batch,
                    "seed": seed,
                    "root_range": root_range,
                    "checker": checker,
                    "failed_rows": failed_rows,
                    "root_cross": (
                        captures[0]["cross_row_l1_relative"]
                        if captures else []
                    ),
                    "child_cross": (
                        captures[1]["cross_row_l1_relative"]
                        if len(captures) > 1 else []
                    ),
                    "error": error,
                }
                rows.append(row)
                print(json.dumps({
                    "batch": batch,
                    "seed": seed,
                    "root_range": root_range,
                    "checker": checker,
                    "failed_rows": failed_rows,
                    "root_cross_max": max(row["root_cross"], default=None),
                    "error": error,
                }, indent=2), flush=True)
    finally:
        sub._e204_rankdef_n96_eigh = ORIGINAL_BOUNDARY
        sub._e507_dense1024_leaf_eigh_skip_newton = ORIGINAL_FAST_LEAF
    result = {
        "experiment": "E1439 band hard seed range depth",
        "submission_sha256": EXPECTED,
        "cases": rows,
        "submission_sha256_at_finish": digest(),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
