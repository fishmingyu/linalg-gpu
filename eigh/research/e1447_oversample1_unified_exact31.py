"""E1447: test p=1/range=2 as a unified whole-batch exact31 root."""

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
from research.e1442_band_child_boundary_ablation import boundary_mode
from research.e1445_band_root_oversampling_oracle import candidate_policy


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = screen.EXPECTED
OUTPUT = ROOT / "results/e1447_oversample1_unified_exact31.json"
ORIGINAL_FAST_LEAF = sub._e507_dense1024_leaf_eigh_skip_newton


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


@torch.no_grad()
def run(data):
    with boundary_mode("identity"), candidate_policy(1, 2):
        return owned.candidate(data, 20, 22, False)


@torch.no_grad()
def main():
    if digest() != EXPECTED:
        raise RuntimeError(digest())
    exact, profiles, _ = screen.exact_input_and_profiles()
    sub._e507_dense1024_leaf_eigh_skip_newton = sub._dense1024_leaf_eigh
    rows = []
    try:
        for profile in ("rowscale", "band", "psd", "rankdef", "nearrank",
                        "spectrum"):
            indices = [i for i, value in enumerate(profiles) if value == profile]
            data = exact.index_select(
                0, torch.tensor(indices, device=exact.device)
            ).contiguous()
            try:
                output = run(data)
                checker = list(check_implementation(data, output))
                error = None
            except Exception as caught:
                torch.cuda.synchronize()
                checker = [False, "exception"]
                error = repr(caught)
            row = {
                "profile": profile,
                "count": len(indices),
                "checker": checker,
                "error": error,
            }
            rows.append(row)
            print(json.dumps(row, indent=2), flush=True)
        try:
            output = run(exact)
            whole_checker = list(check_implementation(exact, output))
            per_profile = []
            for profile in sorted(set(profiles)):
                indices = torch.tensor(
                    [i for i, value in enumerate(profiles) if value == profile],
                    device=exact.device,
                )
                per_profile.append({
                    "profile": profile,
                    "checker": list(check_implementation(
                        exact.index_select(0, indices),
                        (output[0].index_select(0, indices),
                         output[1].index_select(0, indices)),
                    )),
                })
            whole_error = None
        except Exception as caught:
            torch.cuda.synchronize()
            whole_checker = [False, "exception"]
            per_profile = []
            whole_error = repr(caught)
    finally:
        sub._e507_dense1024_leaf_eigh_skip_newton = ORIGINAL_FAST_LEAF
    result = {
        "experiment": "E1447 oversample1 range2 unified exact31",
        "submission_sha256": EXPECTED,
        "profile_batches": rows,
        "whole_checker": whole_checker,
        "whole_profile_checks": per_profile,
        "whole_error": whole_error,
        "submission_sha256_at_finish": digest(),
        "submission_modified": False,
    }
    print(json.dumps({
        "whole_checker": whole_checker,
        "whole_profile_checks": per_profile,
        "whole_error": whole_error,
    }, indent=2), flush=True)
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
