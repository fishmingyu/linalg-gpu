"""E1448: coordinate versus dense seeds for p=1/2 oversampled roots."""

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
from research.e1411_rankdef_boundary_diagnostic import identity_boundary


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = screen.EXPECTED
OUTPUT = ROOT / "results/e1448_oversampling_seed_modes.json"
ORIGINAL_SPLIT = sub.spectral_split_fast_cholesky
ORIGINAL_CHILD_COMPLETE = sub._lapack_active256_complete
ORIGINAL_FAST_LEAF = sub._e507_dense1024_leaf_eigh_skip_newton
ORIGINAL_BOUNDARY = sub._e204_rankdef_n96_eigh


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


@torch.no_grad()
def root(matrix, oversample, iterations, seed_mode):
    batch, n, _ = matrix.shape
    rank = n // 2
    median, lower, upper = exact_stats(matrix)
    radius = torch.maximum(
        (lower - median).abs(), (upper - median).abs()
    ).clamp_min(1.0e-20) * 1.2
    sign = sub._shift_scale_symmetric(matrix, median, radius)
    for _ in range(20):
        square = sign @ sign
        sign = torch.baddbmm(sign, sign, square, beta=1.5, alpha=-0.5)
    projector = sub._e485_float_sign_projector(sign)
    width = rank + oversample
    if seed_mode == "identity":
        low = torch.eye(n, device=matrix.device)[:, :width]
        low = low.expand(batch, -1, -1).clone()
    elif seed_mode == "random":
        generator = torch.Generator(device=matrix.device)
        generator.manual_seed(20260706 + n + oversample)
        low = torch.randn(
            (batch, n, width), device=matrix.device, dtype=matrix.dtype,
            generator=generator,
        ) / math.sqrt(float(n))
    else:
        raise ValueError(seed_mode)
    for iteration in range(iterations):
        low = projector @ low
        if (iteration + 1) % 3 == 0:
            low = torch.linalg.qr(low, mode="reduced")[0]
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
def candidate_policy(oversample, iterations, seed_mode):
    policy.ROOT_RANDOM = True
    policy.CHILD_RANDOM = True

    def wrapper(matrix, *args, **kwargs):
        previous = torch.get_float32_matmul_precision()
        torch.set_float32_matmul_precision("highest")
        try:
            if matrix.shape[-1] == 1024:
                return root(matrix, oversample, iterations, seed_mode)
            kwargs["lanczos_stats_fn"] = exact_stats
            kwargs["center_mode"] = "lanczos"
            return policy.POLICY_SPLIT(matrix, *args, **kwargs)
        finally:
            torch.set_float32_matmul_precision(previous)

    sub._e204_rankdef_n96_eigh = identity_boundary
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
def main():
    if digest() != EXPECTED:
        raise RuntimeError(digest())
    exact, profiles, _ = screen.exact_input_and_profiles()
    sub._e507_dense1024_leaf_eigh_skip_newton = sub._dense1024_leaf_eigh
    rows = []
    try:
        for profile in ("rowscale", "rankdef", "nearrank", "psd", "spectrum"):
            indices = [i for i, value in enumerate(profiles) if value == profile]
            data = exact.index_select(
                0, torch.tensor(indices, device=exact.device)
            ).contiguous()
            for seed_mode in ("identity", "random"):
                for oversample in (1, 2):
                    for iterations in (2, 3, 6):
                        try:
                            with candidate_policy(
                                oversample, iterations, seed_mode
                            ):
                                output = owned.candidate(data, 20, 22, False)
                            checker = list(check_implementation(data, output))
                            error = None
                        except Exception as caught:
                            torch.cuda.synchronize()
                            checker = [False, "exception"]
                            error = repr(caught)
                        row = {
                            "profile": profile,
                            "count": len(indices),
                            "seed_mode": seed_mode,
                            "oversample": oversample,
                            "iterations": iterations,
                            "checker": checker,
                            "error": error,
                        }
                        rows.append(row)
                        print(json.dumps(row, indent=2), flush=True)
    finally:
        sub._e507_dense1024_leaf_eigh_skip_newton = ORIGINAL_FAST_LEAF
    result = {
        "experiment": "E1448 oversampling seed modes",
        "submission_sha256": EXPECTED,
        "cases": rows,
        "submission_sha256_at_finish": digest(),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
