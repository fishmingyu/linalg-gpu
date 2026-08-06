"""E1415: shallow matrix-sign as a soft rank-512 subspace filter."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import torch

import submission as sub
from reference import check_implementation
from research import e1393_exact31_dense_owned_refresh as screen
from research import e1395_exact31_deeper_sign as owned
from research.e1411_rankdef_boundary_diagnostic import identity_boundary
from research.e1414_nonoracle_center_retest import candidate_policy


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = screen.EXPECTED
OUTPUT = ROOT / "results/e1415_soft_filter_sign_depth.json"
ORIGINAL_FAST_LEAF = sub._e507_dense1024_leaf_eigh_skip_newton
ORIGINAL_BOUNDARY = sub._e204_rankdef_n96_eigh


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


@torch.no_grad()
def main():
    if digest() != EXPECTED:
        raise RuntimeError(digest())
    exact, profiles, _ = screen.exact_input_and_profiles()
    sub._e507_dense1024_leaf_eigh_skip_newton = sub._dense1024_leaf_eigh
    sub._e204_rankdef_n96_eigh = identity_boundary
    variants = []
    for root_sign, child_sign in ((4, 6), (6, 8), (8, 10), (10, 12),
                                  (12, 14)):
        rows = []
        for profile in ("psd", "rankdef", "nearrank", "spectrum"):
            indices = [i for i, value in enumerate(profiles) if value == profile]
            data = exact.index_select(
                0, torch.tensor(indices, device=exact.device)
            ).contiguous()
            try:
                with candidate_policy("adaptive"):
                    output = owned.candidate(
                        data, root_sign, child_sign, False
                    )
                row = {
                    "profile": profile,
                    "count": len(indices),
                    "checker": list(check_implementation(data, output)),
                    "finite": bool(torch.isfinite(output[0]).all() and
                                   torch.isfinite(output[1]).all()),
                    "error": None,
                }
            except Exception as error:
                torch.cuda.synchronize()
                row = {
                    "profile": profile,
                    "count": len(indices),
                    "checker": [False, "exception"],
                    "finite": False,
                    "error": repr(error),
                }
            rows.append(row)
            print(json.dumps({
                "root_sign": root_sign, "child_sign": child_sign, **row
            }, indent=2), flush=True)
        variants.append({
            "root_sign": root_sign, "child_sign": child_sign,
            "profiles": rows,
        })
    sub._e204_rankdef_n96_eigh = ORIGINAL_BOUNDARY
    sub._e507_dense1024_leaf_eigh_skip_newton = ORIGINAL_FAST_LEAF
    OUTPUT.write_text(json.dumps({
        "experiment": "E1415 soft filter sign depth",
        "submission_sha256": EXPECTED,
        "variants": variants,
        "submission_sha256_at_finish": digest(),
        "submission_modified": False,
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
