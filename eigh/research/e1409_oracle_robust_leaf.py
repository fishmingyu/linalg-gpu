"""E1409: determine whether remaining rowscale/rankdef failure is fast leaf."""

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


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = screen.EXPECTED
OUTPUT = ROOT / "results/e1409_oracle_robust_leaf.json"
ORIGINAL_FAST_LEAF = sub._e507_dense1024_leaf_eigh_skip_newton


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


@torch.no_grad()
def main():
    if digest() != EXPECTED:
        raise RuntimeError(digest())
    exact, profiles, _ = screen.exact_input_and_profiles()
    rows = []
    for robust in (False, True):
        sub._e507_dense1024_leaf_eigh_skip_newton = (
            sub._dense1024_leaf_eigh if robust else ORIGINAL_FAST_LEAF
        )
        cases = []
        for profile in ("rowscale", "rankdef", "psd", "spectrum", "band"):
            index = profiles.index(profile)
            data = exact[index:index + 1].contiguous()
            random_seed = profile == "band"
            try:
                with candidate_policy(random_seed):
                    output = owned.candidate(data, 20, 22, False)
                row = {
                    "profile": profile,
                    "checker": list(check_implementation(data, output)),
                    "finite": bool(torch.isfinite(output[0]).all() and
                                   torch.isfinite(output[1]).all()),
                    "error": None,
                }
            except Exception as error:
                torch.cuda.synchronize()
                row = {
                    "profile": profile,
                    "checker": [False, "exception"],
                    "finite": False,
                    "error": repr(error),
                }
            cases.append(row)
            print(json.dumps({"robust_leaf": robust, **row}, indent=2),
                  flush=True)
        rows.append({"robust_leaf": robust, "cases": cases})
    sub._e507_dense1024_leaf_eigh_skip_newton = ORIGINAL_FAST_LEAF
    OUTPUT.write_text(json.dumps({
        "experiment": "E1409 oracle robust leaf",
        "submission_sha256": EXPECTED,
        "variants": rows,
        "submission_sha256_at_finish": digest(),
        "submission_modified": False,
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
