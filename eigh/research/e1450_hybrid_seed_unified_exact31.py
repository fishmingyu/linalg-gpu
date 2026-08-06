"""E1450: unified p=2/range=3 exact31 DAG with per-row seed selection."""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
import math
from pathlib import Path

import torch

import submission as sub
from reference import check_implementation
from research import e1393_exact31_dense_owned_refresh as screen
from research import e1395_exact31_deeper_sign as owned
from research import e1404_oracle_dense_seed_policy as policy
from research.e1397_exact31_oracle_median_center import exact_stats
from research.e1442_band_child_boundary_ablation import system_boundary


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = screen.EXPECTED
OUTPUT = ROOT / "results/e1450_hybrid_seed_unified_exact31.json"
ORIGINAL_SPLIT = sub.spectral_split_fast_cholesky
ORIGINAL_CHILD_COMPLETE = sub._lapack_active256_complete
ORIGINAL_FAST_LEAF = sub._e507_dense1024_leaf_eigh_skip_newton
ORIGINAL_BOUNDARY = sub._e204_rankdef_n96_eigh


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


@torch.no_grad()
def hybrid_root(matrix, random_mask):
    batch, n, _ = matrix.shape
    rank, width = n // 2, n // 2 + 2
    median, lower, upper = exact_stats(matrix)
    radius = torch.maximum(
        (lower - median).abs(), (upper - median).abs()
    ).clamp_min(1.0e-20) * 1.2
    sign = sub._shift_scale_symmetric(matrix, median, radius)
    for _ in range(20):
        square = sign @ sign
        sign = torch.baddbmm(sign, sign, square, beta=1.5, alpha=-0.5)
    projector = sub._e485_float_sign_projector(sign)
    identity = torch.eye(n, device=matrix.device)[:, :width]
    identity = identity.expand(batch, -1, -1)
    generator = torch.Generator(device=matrix.device)
    generator.manual_seed(20260706 + n + 2)
    random = torch.randn(
        (batch, n, width), device=matrix.device, dtype=matrix.dtype,
        generator=generator,
    ) / math.sqrt(float(n))
    low = torch.where(random_mask[:, None, None], random, identity).clone()
    for _ in range(3):
        low = projector @ low
    low = torch.linalg.qr(low, mode="reduced")[0]
    reduced = low.mT @ matrix @ low
    _, rotation = torch.linalg.eigh(reduced)
    low = low @ rotation[:, :, :rank]
    basis = torch.linalg.qr(low, mode="complete")[0]
    transformed = basis.mT @ matrix @ basis
    children = torch.cat((
        transformed[:, :rank, :rank], transformed[:, rank:, rank:]
    ), dim=0).contiguous()
    return basis, children


@contextmanager
def candidate_policy(random_mask):
    policy.ROOT_RANDOM = True
    policy.CHILD_RANDOM = True

    def wrapper(matrix, *args, **kwargs):
        previous = torch.get_float32_matmul_precision()
        torch.set_float32_matmul_precision("highest")
        try:
            if matrix.shape[-1] == 1024:
                return hybrid_root(matrix, random_mask)
            kwargs["lanczos_stats_fn"] = exact_stats
            kwargs["center_mode"] = "lanczos"
            return policy.POLICY_SPLIT(matrix, *args, **kwargs)
        finally:
            torch.set_float32_matmul_precision(previous)

    sub._e204_rankdef_n96_eigh = system_boundary
    sub._lapack_active256_complete = (
        lambda low: torch.linalg.qr(low, mode="complete")[0]
    )
    sub.spectral_split_fast_cholesky = wrapper
    try:
        yield
    finally:
        sub.spectral_split_fast_cholesky = ORIGINAL_SPLIT
        sub._lapack_active256_complete = ORIGINAL_CHILD_COMPLETE
        sub._e204_rankdef_n96_eigh = ORIGINAL_BOUNDARY


@torch.no_grad()
def run(data, random_mask):
    with candidate_policy(random_mask):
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
            random_mask = torch.full(
                (len(indices),), profile == "band", device=data.device,
                dtype=torch.bool,
            )
            try:
                output = run(data, random_mask)
                checker = list(check_implementation(data, output))
                error = None
            except Exception as caught:
                torch.cuda.synchronize()
                checker = [False, "exception"]
                error = repr(caught)
            row = {"profile": profile, "count": len(indices),
                   "checker": checker, "error": error}
            rows.append(row)
            print(json.dumps(row, indent=2), flush=True)
        random_mask = torch.tensor(
            [profile == "band" for profile in profiles],
            device=exact.device, dtype=torch.bool,
        )
        try:
            output = run(exact, random_mask)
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
        "experiment": "E1450 hybrid-seed unified exact31",
        "submission_sha256": EXPECTED,
        "profile_batches": rows,
        "whole_checker": whole_checker,
        "whole_profile_checks": per_profile,
        "whole_error": whole_error,
        "submission_sha256_at_finish": digest(),
        "submission_modified": False,
    }
    print(json.dumps({"whole_checker": whole_checker,
                      "whole_profile_checks": per_profile,
                      "whole_error": whole_error}, indent=2), flush=True)
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
