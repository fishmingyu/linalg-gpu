"""E1445: root range oversampling oracle for tiny median-gap band rows."""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
import math
from pathlib import Path

import torch

import submission as sub
from reference import check_implementation, generate_input
from research import e1393_exact31_dense_owned_refresh as screen
from research import e1395_exact31_deeper_sign as owned
from research import e1404_oracle_dense_seed_policy as policy
from research.e1397_exact31_oracle_median_center import exact_stats


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = screen.EXPECTED
OUTPUT = ROOT / "results/e1445_band_root_oversampling_oracle.json"
ORIGINAL_SPLIT = sub.spectral_split_fast_cholesky
ORIGINAL_CHILD_COMPLETE = sub._lapack_active256_complete
ORIGINAL_FAST_LEAF = sub._e507_dense1024_leaf_eigh_skip_newton


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


@torch.no_grad()
def oversampled_root(matrix, oversample, sign_iterations, range_iterations):
    batch, n, _ = matrix.shape
    rank = n // 2
    median, lower, upper = exact_stats(matrix)
    radius = torch.maximum(
        (lower - median).abs(), (upper - median).abs()
    ).clamp_min(1.0e-20) * 1.2
    sign = sub._shift_scale_symmetric(matrix, median, radius)
    for _ in range(sign_iterations):
        square = sign @ sign
        sign = torch.baddbmm(sign, sign, square, beta=1.5, alpha=-0.5)
    projector = sub._e485_float_sign_projector(sign)
    generator = torch.Generator(device=matrix.device)
    generator.manual_seed(20260706 + n + oversample)
    width = rank + oversample
    low = torch.randn(
        (batch, n, width), device=matrix.device, dtype=matrix.dtype,
        generator=generator,
    ) / math.sqrt(float(n))
    for iteration in range(range_iterations):
        low = projector @ low
        if (iteration + 1) % 3 == 0:
            low = torch.linalg.qr(low, mode="reduced")[0]
    low = torch.linalg.qr(low, mode="reduced")[0]
    reduced = low.mT @ matrix @ low
    reduced_values, reduced_vectors = torch.linalg.eigh(reduced)
    del reduced_values
    low = low @ reduced_vectors[:, :, :rank]
    basis = torch.linalg.qr(low, mode="complete")[0]
    transformed = basis.mT @ matrix @ basis
    children = torch.cat((
        transformed[:, :rank, :rank],
        transformed[:, rank:, rank:],
    ), dim=0).contiguous()
    return basis, children


@contextmanager
def candidate_policy(oversample, root_range):
    policy.ROOT_RANDOM = True
    policy.CHILD_RANDOM = True

    def split_wrapper(matrix, *args, **kwargs):
        previous = torch.get_float32_matmul_precision()
        torch.set_float32_matmul_precision("highest")
        try:
            if matrix.shape[-1] == 1024:
                return oversampled_root(
                    matrix, oversample, kwargs["sign_iterations"], root_range
                )
            kwargs["lanczos_stats_fn"] = exact_stats
            kwargs["center_mode"] = "lanczos"
            return policy.POLICY_SPLIT(matrix, *args, **kwargs)
        finally:
            torch.set_float32_matmul_precision(previous)

    sub._lapack_active256_complete = (
        lambda low: torch.linalg.qr(low, mode="complete")[0]
    )
    sub.spectral_split_fast_cholesky = split_wrapper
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
    band_indices = [i for i, value in enumerate(profiles) if value == "band"]
    datasets = [("official_exact_band11", exact.index_select(
        0, torch.tensor(band_indices, device=exact.device)
    ).contiguous())]
    for batch, seed in ((4, 46453), (11, 53516), (16, 58561),
                        (16, 1016127)):
        datasets.append((
            f"band_b{batch}_s{seed}",
            generate_input(batch, 1024, 2, seed, "band"),
        ))
    sub._e507_dense1024_leaf_eigh_skip_newton = sub._dense1024_leaf_eigh
    rows = []
    try:
        for oversample in (0, 1, 2, 4, 8, 16):
            for root_range in (3, 6):
                for label, data in datasets:
                    try:
                        with candidate_policy(oversample, root_range):
                            output = owned.candidate(data, 20, 22, False)
                        checker = list(check_implementation(data, output))
                        error = None
                    except Exception as caught:
                        torch.cuda.synchronize()
                        checker = [False, "exception"]
                        error = repr(caught)
                    row = {
                        "oversample": oversample,
                        "root_range": root_range,
                        "dataset": label,
                        "batch": int(data.shape[0]),
                        "checker": checker,
                        "error": error,
                    }
                    rows.append(row)
                    print(json.dumps(row, indent=2), flush=True)
    finally:
        sub._e507_dense1024_leaf_eigh_skip_newton = ORIGINAL_FAST_LEAF
    result = {
        "experiment": "E1445 band root oversampling oracle",
        "submission_sha256": EXPECTED,
        "cases": rows,
        "submission_sha256_at_finish": digest(),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
