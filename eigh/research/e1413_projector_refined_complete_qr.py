"""E1413: stable thin QR followed by projector refinement and SIMT CQR."""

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
from research.e1407_owned_child_complete_qr import cqr_simt, random_seed
from research.e1411_rankdef_boundary_diagnostic import identity_boundary


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = screen.EXPECTED
OUTPUT = ROOT / "results/e1413_projector_refined_complete_qr.json"
ORIGINAL_SPLIT = sub.spectral_split_fast_cholesky
ORIGINAL_CHILD_COMPLETE = sub._lapack_active256_complete
ORIGINAL_FAST_LEAF = sub._e507_dense1024_leaf_eigh_skip_newton
ORIGINAL_BOUNDARY = sub._e204_rankdef_n96_eigh
POLICY_GLOBALS = policy.POLICY_SPLIT.__wrapped__.__globals__
ORIGINAL_PROJECTOR = POLICY_GLOBALS["_e485_float_sign_projector"]
CURRENT_PROJECTOR = None


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


@torch.no_grad()
def capture_projector(sign):
    global CURRENT_PROJECTOR
    CURRENT_PROJECTOR = ORIGINAL_PROJECTOR(sign)
    return CURRENT_PROJECTOR


@torch.no_grad()
def stable_complete(matrix, refinement_steps):
    low = sub._e1233_lapack_active256_thin(matrix.contiguous())
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    for _ in range(refinement_steps):
        low = CURRENT_PROJECTOR @ low
        low = cqr_simt(low, 1, ridge=1.0e-7)
    high = random_seed(matrix, 1024)
    high -= low @ (low.mT @ high)
    torch.set_float32_matmul_precision(previous)
    high = sub._e1233_lapack_active256_thin(high.contiguous())
    torch.set_float32_matmul_precision("highest")
    high -= low @ (low.mT @ high)
    high = cqr_simt(high, 1, ridge=1.0e-7)
    basis = torch.cat((low, high), dim=-1)
    torch.set_float32_matmul_precision(previous)
    return basis


@contextmanager
def candidate_policy(random_input_seed, refinement_steps):
    policy.ROOT_RANDOM = random_input_seed
    policy.CHILD_RANDOM = random_input_seed

    def wrapper(matrix, *args, **kwargs):
        kwargs["lanczos_stats_fn"] = exact_stats
        kwargs["center_mode"] = "lanczos"
        previous = torch.get_float32_matmul_precision()
        torch.set_float32_matmul_precision("highest")
        try:
            return policy.POLICY_SPLIT(matrix, *args, **kwargs)
        finally:
            torch.set_float32_matmul_precision(previous)

    POLICY_GLOBALS["_e485_float_sign_projector"] = capture_projector
    sub._lapack_active256_complete = lambda low: stable_complete(
        low, refinement_steps
    )
    sub.spectral_split_fast_cholesky = wrapper
    try:
        yield
    finally:
        POLICY_GLOBALS["_e485_float_sign_projector"] = ORIGINAL_PROJECTOR
        sub._lapack_active256_complete = ORIGINAL_CHILD_COMPLETE
        sub.spectral_split_fast_cholesky = ORIGINAL_SPLIT


@torch.no_grad()
def main():
    if digest() != EXPECTED:
        raise RuntimeError(digest())
    exact, profiles, _ = screen.exact_input_and_profiles()
    sub._e507_dense1024_leaf_eigh_skip_newton = sub._dense1024_leaf_eigh
    sub._e204_rankdef_n96_eigh = identity_boundary
    variants = []
    for refinement_steps in (1, 2):
        rows = []
        for profile in ("band", "rowscale", "psd", "rankdef", "nearrank",
                        "spectrum"):
            indices = [i for i, value in enumerate(profiles) if value == profile]
            data = exact.index_select(
                0, torch.tensor(indices, device=exact.device)
            ).contiguous()
            try:
                with candidate_policy(profile == "band", refinement_steps):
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
            print(json.dumps({"refinement_steps": refinement_steps, **row},
                             indent=2), flush=True)
        variants.append({"refinement_steps": refinement_steps, "profiles": rows})
    sub._e204_rankdef_n96_eigh = ORIGINAL_BOUNDARY
    sub._e507_dense1024_leaf_eigh_skip_newton = ORIGINAL_FAST_LEAF
    OUTPUT.write_text(json.dumps({
        "experiment": "E1413 projector refined complete QR",
        "submission_sha256": EXPECTED,
        "variants": variants,
        "submission_sha256_at_finish": digest(),
        "submission_modified": False,
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
