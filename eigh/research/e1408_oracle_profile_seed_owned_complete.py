"""E1408: oracle profiles with structural root seed and owned complete QR."""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
from pathlib import Path

import torch

import submission as sub
from reference import check_implementation
from research import e1393_exact31_dense_owned_refresh as screen
from research import e1395_exact31_deeper_sign as owned
from research import e1404_oracle_dense_seed_policy as policy
from research.e1397_exact31_oracle_median_center import exact_stats
from research.e1398_oracle_split_phase_diagnostic import split_stats
from research.e1407_owned_child_complete_qr import complete_owned


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = screen.EXPECTED
OUTPUT = ROOT / "results/e1408_oracle_profile_seed_owned_complete.json"
ORIGINAL_SPLIT = sub.spectral_split_fast_cholesky
ORIGINAL_CHILD_COMPLETE = sub._lapack_active256_complete
CAPTURES = []


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


@contextmanager
def candidate_policy(random_seed):
    policy.ROOT_RANDOM = random_seed
    policy.CHILD_RANDOM = random_seed

    def wrapper(matrix, *args, **kwargs):
        kwargs["lanczos_stats_fn"] = exact_stats
        kwargs["center_mode"] = "lanczos"
        previous = torch.get_float32_matmul_precision()
        torch.set_float32_matmul_precision("highest")
        try:
            basis, children = policy.POLICY_SPLIT(matrix, *args, **kwargs)
        finally:
            torch.set_float32_matmul_precision(previous)
        CAPTURES.append(split_stats(matrix, basis))
        return basis, children

    sub._lapack_active256_complete = lambda low: complete_owned(
        low, "simt2_random"
    )
    sub.spectral_split_fast_cholesky = wrapper
    try:
        yield
    finally:
        sub.spectral_split_fast_cholesky = ORIGINAL_SPLIT
        sub._lapack_active256_complete = ORIGINAL_CHILD_COMPLETE


@torch.no_grad()
def main():
    if digest() != EXPECTED:
        raise RuntimeError(digest())
    exact, profiles, _ = screen.exact_input_and_profiles()
    rows = []
    for random_seed in (False, True):
        cases = []
        for profile in ("band", "rowscale", "psd", "rankdef", "spectrum"):
            index = profiles.index(profile)
            data = exact[index:index + 1].contiguous()
            CAPTURES.clear()
            try:
                with candidate_policy(random_seed):
                    output = owned.candidate(data, 20, 22, False)
                row = {
                    "profile": profile,
                    "checker": list(check_implementation(data, output)),
                    "splits": CAPTURES.copy(),
                    "finite": bool(torch.isfinite(output[0]).all() and
                                   torch.isfinite(output[1]).all()),
                    "error": None,
                }
            except Exception as error:
                torch.cuda.synchronize()
                row = {
                    "profile": profile,
                    "checker": [False, "exception"],
                    "splits": CAPTURES.copy(),
                    "finite": False,
                    "error": repr(error),
                }
            cases.append(row)
            print(json.dumps({
                "seed": "random" if random_seed else "identity", **row
            }, indent=2), flush=True)
        rows.append({
            "seed": "random" if random_seed else "identity", "cases": cases
        })
    OUTPUT.write_text(json.dumps({
        "experiment": "E1408 oracle profile seed plus owned complete QR",
        "submission_sha256": EXPECTED,
        "variants": rows,
        "submission_sha256_at_finish": digest(),
        "submission_modified": False,
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
