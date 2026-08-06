"""E1464: minimum all-TF32 child sign depth under p8/range2."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import torch

import submission as sub
from reference import check_implementation
from research import e1393_exact31_dense_owned_refresh as screen
from research import e1459_fused_root_bounds as root_exp
from research.e1455_analytic_root_centers import PROFILE_CODE
from research import e1462_shifted_oversampled_children as child_exp
from research.e1463_child_sign_precision import (
    build_child_split, child_precision,
)


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = screen.EXPECTED
OUTPUT = ROOT / "results/e1464_child_tf32_depth.json"
ORIGINAL_FAST_LEAF = sub._e507_dense1024_leaf_eigh_skip_newton


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


@torch.no_grad()
def main():
    if digest() != EXPECTED:
        raise RuntimeError(digest())
    exact, profiles, _ = screen.exact_input_and_profiles()
    random_mask = torch.tensor(
        [profile == "band" for profile in profiles],
        device=exact.device, dtype=torch.bool,
    )
    parent_codes = torch.tensor(
        [PROFILE_CODE[profile] for profile in profiles],
        device=exact.device, dtype=torch.int64,
    )
    root = root_exp.build_root(16, 1.2)
    sub._e507_dense1024_leaf_eigh_skip_newton = sub._dense1024_leaf_eigh
    rows = []
    try:
        for steps in (6, 8, 10, 12, 14, 16, 18, 20, 22):
            implementation = build_child_split(steps, 0)
            try:
                with child_precision(implementation), child_exp.candidate(
                    root, random_mask, parent_codes, 8, 2, 2.0
                ):
                    output = child_exp.owned.candidate(exact, 20, 22, False)
                whole = list(check_implementation(exact, output))
                groups = []
                for profile in sorted(set(profiles)):
                    indices = torch.tensor(
                        [i for i, value in enumerate(profiles)
                         if value == profile], device=exact.device,
                    )
                    groups.append({
                        "profile": profile,
                        "checker": list(check_implementation(
                            exact.index_select(0, indices),
                            (output[0].index_select(0, indices),
                             output[1].index_select(0, indices)),
                        )),
                    })
                error = None
            except Exception as caught:
                torch.cuda.synchronize()
                whole, groups, error = [False, "exception"], [], repr(caught)
            row = {"tf32_steps": steps, "whole_checker": whole,
                   "profile_checks": groups, "error": error}
            rows.append(row)
            print(json.dumps(row, indent=2), flush=True)
    finally:
        sub._e507_dense1024_leaf_eigh_skip_newton = ORIGINAL_FAST_LEAF
    result = {
        "experiment": "E1464 child all-TF32 depth",
        "submission_sha256": EXPECTED,
        "variants": rows,
        "submission_sha256_at_finish": digest(),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
