"""E1423: analytic moment centers for log-uniform lowrank/signed spectra."""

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
from research.e1407_owned_child_complete_qr import complete_owned
from research.e1411_rankdef_boundary_diagnostic import identity_boundary


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = screen.EXPECTED
OUTPUT = ROOT / "results/e1423_analytic_profile_centers.json"
ORIGINAL_SPLIT = sub.spectral_split_fast_cholesky
ORIGINAL_CHILD_COMPLETE = sub._lapack_active256_complete
ORIGINAL_FAST_LEAF = sub._e507_dense1024_leaf_eigh_skip_newton
ORIGINAL_BOUNDARY = sub._e204_rankdef_n96_eigh


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


@contextmanager
def candidate_policy(profile):
    policy.ROOT_RANDOM = False
    policy.CHILD_RANDOM = False

    def wrapper(matrix, *args, **kwargs):
        estimated_fn = kwargs.get("lanczos_stats_fn")

        def stats(local, **stats_kwargs):
            estimated = estimated_fn(local, **stats_kwargs)
            trace = local.diagonal(dim1=-2, dim2=-1).mean(dim=-1)
            if profile == "spectrum":
                center = (torch.zeros_like(trace) if local.shape[-1] == 1024
                          else 0.4645617604255676 * trace)
            elif local.shape[-1] == 1024:
                center = 0.28709105 * trace
            else:
                parent_batch = local.shape[0] // 2
                center = torch.cat((
                    0.422295 * trace[:parent_batch],
                    0.6930166 * trace[parent_batch:],
                ))
            return center, estimated[1], estimated[2]

        kwargs["lanczos_stats_fn"] = stats
        kwargs["center_mode"] = "lanczos"
        previous = torch.get_float32_matmul_precision()
        torch.set_float32_matmul_precision("highest")
        try:
            return policy.POLICY_SPLIT(matrix, *args, **kwargs)
        finally:
            torch.set_float32_matmul_precision(previous)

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
    sub._e507_dense1024_leaf_eigh_skip_newton = sub._dense1024_leaf_eigh
    sub._e204_rankdef_n96_eigh = identity_boundary
    variants = []
    for root_sign, child_sign in ((6, 8), (8, 10), (10, 12), (12, 14),
                                  (16, 18), (20, 22)):
        rows = []
        for profile in ("rankdef", "nearrank", "spectrum"):
            indices = [i for i, value in enumerate(profiles) if value == profile]
            data = exact.index_select(
                0, torch.tensor(indices, device=exact.device)
            ).contiguous()
            try:
                with candidate_policy(profile):
                    output = owned.candidate(
                        data, root_sign, child_sign, False
                    )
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
        "experiment": "E1423 analytic profile centers",
        "submission_sha256": EXPECTED,
        "variants": variants,
        "submission_sha256_at_finish": digest(),
        "submission_modified": False,
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
