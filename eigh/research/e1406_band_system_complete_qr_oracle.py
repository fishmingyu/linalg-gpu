"""E1406: oracle band chain with system complete QR at root and/or child."""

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


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = screen.EXPECTED
OUTPUT = ROOT / "results/e1406_band_system_complete_qr_oracle.json"
ORIGINAL_SPLIT = sub.spectral_split_fast_cholesky
ORIGINAL_ROOT_COMPLETE = sub.compact_wy_orthogonalize_1024x384
ORIGINAL_CHILD_COMPLETE = sub._lapack_active256_complete
CAPTURES = []


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


@contextmanager
def candidate_policy(root_system, child_system):
    policy.ROOT_RANDOM = True
    policy.CHILD_RANDOM = True

    def root_complete(_unused, low, **kwargs):
        if root_system and low.shape[-2:] == (1024, 512):
            return torch.linalg.qr(low, mode="complete")[0]
        return ORIGINAL_ROOT_COMPLETE(_unused, low, **kwargs)

    def child_complete(low):
        if child_system:
            return torch.linalg.qr(low, mode="complete")[0]
        return ORIGINAL_CHILD_COMPLETE(low)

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

    sub.compact_wy_orthogonalize_1024x384 = root_complete
    sub._lapack_active256_complete = child_complete
    sub.spectral_split_fast_cholesky = wrapper
    try:
        yield
    finally:
        sub.spectral_split_fast_cholesky = ORIGINAL_SPLIT
        sub.compact_wy_orthogonalize_1024x384 = ORIGINAL_ROOT_COMPLETE
        sub._lapack_active256_complete = ORIGINAL_CHILD_COMPLETE


@torch.no_grad()
def main():
    if digest() != EXPECTED:
        raise RuntimeError(digest())
    exact, profiles, _ = screen.exact_input_and_profiles()
    data = exact[profiles.index("band"):profiles.index("band") + 1]
    rows = []
    for label, root_system, child_system in (
        ("custom_custom", False, False),
        ("custom_system", False, True),
        ("system_custom", True, False),
        ("system_system", True, True),
    ):
        CAPTURES.clear()
        try:
            with candidate_policy(root_system, child_system):
                output = owned.candidate(data, 20, 22, False)
            row = {
                "variant": label,
                "checker": list(check_implementation(data, output)),
                "splits": CAPTURES.copy(),
                "finite": bool(torch.isfinite(output[0]).all() and
                               torch.isfinite(output[1]).all()),
                "error": None,
            }
        except Exception as error:
            torch.cuda.synchronize()
            row = {
                "variant": label,
                "checker": [False, "exception"],
                "splits": CAPTURES.copy(),
                "finite": False,
                "error": repr(error),
            }
        rows.append(row)
        print(json.dumps(row, indent=2), flush=True)
    OUTPUT.write_text(json.dumps({
        "experiment": "E1406 system complete QR oracle",
        "submission_sha256": EXPECTED,
        "variants": rows,
        "submission_sha256_at_finish": digest(),
        "submission_modified": False,
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
