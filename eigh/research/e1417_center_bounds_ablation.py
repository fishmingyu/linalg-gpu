"""E1417: separate center error from spectral-bound error in owned splits."""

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
OUTPUT = ROOT / "results/e1417_center_bounds_ablation.json"
ORIGINAL_SPLIT = sub.spectral_split_fast_cholesky
ORIGINAL_CHILD_COMPLETE = sub._lapack_active256_complete
ORIGINAL_FAST_LEAF = sub._e507_dense1024_leaf_eigh_skip_newton
ORIGINAL_BOUNDARY = sub._e204_rankdef_n96_eigh


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


@contextmanager
def candidate_policy(ablation):
    policy.ROOT_RANDOM = False
    policy.CHILD_RANDOM = False

    def wrapper(matrix, *args, **kwargs):
        estimated_fn = kwargs.get("lanczos_stats_fn")

        def stats(local, **stats_kwargs):
            estimated = estimated_fn(local, **stats_kwargs)
            values = torch.linalg.eigvalsh(local)
            n = local.shape[-1]
            exact_center = 0.5 * (values[:, n // 2 - 1] +
                                  values[:, n // 2])
            exact_lower, exact_upper = values[:, 0], values[:, -1]
            if ablation == "exact_center_estimated_bounds":
                return exact_center, estimated[1], estimated[2]
            if ablation == "estimated_center_exact_bounds":
                return estimated[0], exact_lower, exact_upper
            if ablation == "trace_center_exact_bounds":
                trace = local.diagonal(dim1=-2, dim2=-1).mean(dim=-1)
                return trace, exact_lower, exact_upper
            return exact_center, exact_lower, exact_upper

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
    for ablation in (
        "exact_all", "exact_center_estimated_bounds",
        "estimated_center_exact_bounds", "trace_center_exact_bounds",
    ):
        rows = []
        for profile in ("psd", "rankdef", "nearrank", "spectrum"):
            indices = [i for i, value in enumerate(profiles) if value == profile]
            data = exact.index_select(
                0, torch.tensor(indices, device=exact.device)
            ).contiguous()
            try:
                with candidate_policy(ablation):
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
            rows.append(row)
            print(json.dumps({"ablation": ablation, **row}, indent=2),
                  flush=True)
        variants.append({"ablation": ablation, "profiles": rows})
    sub._e204_rankdef_n96_eigh = ORIGINAL_BOUNDARY
    sub._e507_dense1024_leaf_eigh_skip_newton = ORIGINAL_FAST_LEAF
    OUTPUT.write_text(json.dumps({
        "experiment": "E1417 center/bounds ablation",
        "submission_sha256": EXPECTED,
        "variants": variants,
        "submission_sha256_at_finish": digest(),
        "submission_modified": False,
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
