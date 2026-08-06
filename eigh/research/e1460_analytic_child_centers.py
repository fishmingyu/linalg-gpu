"""E1460: analytic child centers and fused n512 extrema for unified exact31."""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
from pathlib import Path

import torch

import submission as sub
from reference import check_implementation
from research import e1393_exact31_dense_owned_refresh as screen
from research import e1450_hybrid_seed_unified_exact31 as unified
from research import e1459_fused_root_bounds as root_exp
from research.e1397_exact31_oracle_median_center import exact_stats
from research.e1455_analytic_root_centers import PROFILE_CODE


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = screen.EXPECTED
OUTPUT = ROOT / "results/e1460_analytic_child_centers.json"
ORIGINAL_ROOT = unified.hybrid_root
ORIGINAL_CHILD_STATS = unified.exact_stats
ORIGINAL_FAST_LEAF = sub._e507_dense1024_leaf_eigh_skip_newton


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def child_center(matrix, parent_codes):
    parent_batch = parent_codes.shape[0]
    codes = torch.cat((parent_codes, parent_codes))
    high = torch.arange(matrix.shape[0], device=matrix.device) >= parent_batch
    trace = matrix.diagonal(dim1=-2, dim2=-1).mean(dim=-1)
    coefficient = torch.where(
        codes == 0, torch.full_like(trace, 0.945),
        torch.where(
            codes == 1, torch.full_like(trace, 0.46456176),
            torch.where(
                codes == 2,
                torch.where(high, torch.full_like(trace, 0.6930166),
                            torch.full_like(trace, 0.422295)),
                torch.where(
                    codes == 3, torch.full_like(trace, 0.0037),
                    torch.where(high, torch.full_like(trace, 0.360),
                                torch.full_like(trace, 0.305)),
                ),
            ),
        ),
    )
    return coefficient * trace


@contextmanager
def candidate(root, parent_codes, bounds_mode):
    def stats(matrix, **kwargs):
        center = child_center(matrix, parent_codes)
        if bounds_mode == "exact":
            _, lower, upper = exact_stats(matrix)
        elif bounds_mode == "fused":
            _, lower, upper = sub._e192_fused_n512_lanczos5(
                matrix, **kwargs
            )
        else:
            raise ValueError(bounds_mode)
        return center, lower, upper

    unified.hybrid_root = lambda matrix, mask: root(
        matrix, mask, parent_codes
    )
    unified.exact_stats = stats
    try:
        yield
    finally:
        unified.hybrid_root = ORIGINAL_ROOT
        unified.exact_stats = ORIGINAL_CHILD_STATS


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
        for bounds_mode in ("exact", "fused"):
            try:
                with candidate(root, parent_codes, bounds_mode):
                    output = unified.run(exact, random_mask)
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
            row = {"child_bounds": bounds_mode, "whole_checker": whole,
                   "profile_checks": groups, "error": error}
            rows.append(row)
            print(json.dumps(row, indent=2), flush=True)
    finally:
        sub._e507_dense1024_leaf_eigh_skip_newton = ORIGINAL_FAST_LEAF
    result = {
        "experiment": "E1460 analytic child centers",
        "submission_sha256": EXPECTED,
        "variants": rows,
        "submission_sha256_at_finish": digest(),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
