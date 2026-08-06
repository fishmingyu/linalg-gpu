"""E1412: close all exact profiles with owned QR, robust leaf, no boundary."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import torch

import submission as sub
from reference import check_implementation
from research import e1393_exact31_dense_owned_refresh as screen
from research import e1395_exact31_deeper_sign as owned
from research.e1408_oracle_profile_seed_owned_complete import candidate_policy
from research.e1411_rankdef_boundary_diagnostic import identity_boundary


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = screen.EXPECTED
OUTPUT = ROOT / "results/e1412_oracle_owned_exact_profiles_closed.json"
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
    rows = []
    for profile in ("band", "rowscale", "psd", "rankdef", "nearrank",
                    "spectrum"):
        indices = [i for i, value in enumerate(profiles) if value == profile]
        data = exact.index_select(
            0, torch.tensor(indices, device=exact.device)
        ).contiguous()
        try:
            with candidate_policy(profile == "band"):
                output = owned.candidate(data, 20, 22, False)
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
        print(json.dumps(row, indent=2), flush=True)
    sub._e204_rankdef_n96_eigh = ORIGINAL_BOUNDARY
    sub._e507_dense1024_leaf_eigh_skip_newton = ORIGINAL_FAST_LEAF
    OUTPUT.write_text(json.dumps({
        "experiment": "E1412 oracle owned exact profile closure",
        "submission_sha256": EXPECTED,
        "profiles": rows,
        "submission_sha256_at_finish": digest(),
        "submission_modified": False,
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
