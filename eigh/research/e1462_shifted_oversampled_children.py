"""E1462: positive child-center rank bias plus oversampling/RR."""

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
from research.e1442_band_child_boundary_ablation import system_boundary
from research import e1459_fused_root_bounds as root_exp
from research.e1455_analytic_root_centers import PROFILE_CODE
from research.e1460_analytic_child_centers import child_center


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = screen.EXPECTED
OUTPUT = ROOT / "results/e1462_shifted_oversampled_children.json"
ORIGINAL_SPLIT = sub.spectral_split_fast_cholesky
ORIGINAL_FAST_LEAF = sub._e507_dense1024_leaf_eigh_skip_newton
ORIGINAL_BOUNDARY = sub._e204_rankdef_n96_eigh


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


@torch.no_grad()
def child_split(matrix, parent_codes, oversample, iterations, band_shift):
    batch, n, _ = matrix.shape
    rank, width = n // 2, n // 2 + oversample
    center = child_center(matrix, parent_codes)
    _, lower, upper = sub._e192_fused_n512_lanczos5(
        matrix, steps=5, probes=2
    )
    codes = torch.cat((parent_codes, parent_codes))
    spacing = (upper - lower) / float(n)
    center = center + torch.where(
        codes == PROFILE_CODE["band"], band_shift * spacing,
        torch.where(codes == PROFILE_CODE["psd"], spacing,
                    torch.zeros_like(spacing)),
    )
    radius = torch.maximum(
        (lower - center).abs(), (upper - center).abs()
    ).clamp_min(1.0e-20) * 1.2
    sign = sub._shift_scale_symmetric(matrix, center, radius)
    torch.set_float32_matmul_precision("highest")
    for _ in range(22):
        square = sign @ sign
        sign = torch.baddbmm(sign, sign, square, beta=1.5, alpha=-0.5)
    projector = sub._e485_float_sign_projector(sign)
    random_mask = codes == PROFILE_CODE["band"]
    identity = torch.eye(n, device=matrix.device)[:, :width]
    identity = identity.expand(batch, -1, -1)
    generator = torch.Generator(device=matrix.device)
    generator.manual_seed(20260706 + n + oversample)
    random = torch.randn(
        (batch, n, width), device=matrix.device, dtype=matrix.dtype,
        generator=generator,
    ) / math.sqrt(float(n))
    low = torch.where(random_mask[:, None, None], random, identity).clone()
    for _ in range(iterations):
        low = projector @ low
    low = torch.linalg.qr(low, mode="reduced")[0]
    reduced = low.mT @ matrix @ low
    _, rotation = torch.linalg.eigh(reduced)
    low = low @ rotation[:, :, :rank]
    basis = torch.linalg.qr(low, mode="complete")[0]
    transformed = basis.mT @ matrix @ basis
    leaves = torch.cat((transformed[:, :rank, :rank],
                        transformed[:, rank:, rank:]), dim=0).contiguous()
    return basis, leaves


@contextmanager
def candidate(root, random_mask, parent_codes, oversample, iterations,
              band_shift):
    def wrapper(matrix, *args, **kwargs):
        previous = torch.get_float32_matmul_precision()
        torch.set_float32_matmul_precision("highest")
        try:
            if matrix.shape[-1] == 1024:
                return root(matrix, random_mask, parent_codes)
            if matrix.shape[-1] == 512:
                return child_split(
                    matrix, parent_codes, oversample, iterations, band_shift
                )
            return ORIGINAL_SPLIT(matrix, *args, **kwargs)
        finally:
            torch.set_float32_matmul_precision(previous)

    sub._e204_rankdef_n96_eigh = system_boundary
    sub.spectral_split_fast_cholesky = wrapper
    try:
        yield
    finally:
        sub.spectral_split_fast_cholesky = ORIGINAL_SPLIT
        sub._e204_rankdef_n96_eigh = ORIGINAL_BOUNDARY


@torch.no_grad()
def main():
    if digest() != EXPECTED:
        raise RuntimeError(digest())
    exact, profiles, _ = screen.exact_input_and_profiles()
    random_mask = torch.tensor(
        [profile == "band" for profile in profiles],
        device=exact.device, dtype=torch.bool,
    )
    parent_codes = torch.tensor(
        [PROFILE_CODE[profile] for profile in profiles],
        device=exact.device, dtype=torch.int64,
    )
    root = root_exp.build_root(16, 1.2)
    sub._e507_dense1024_leaf_eigh_skip_newton = sub._dense1024_leaf_eigh
    rows = []
    try:
        for oversample in (8, 12, 16):
            for iterations in (2, 3):
                for band_shift in (2.0, 3.0, 4.0, 5.0):
                    try:
                        with candidate(root, random_mask, parent_codes,
                                       oversample, iterations, band_shift):
                            output = owned.candidate(exact, 20, 22, False)
                        whole = list(check_implementation(exact, output))
                        groups = []
                        for profile in sorted(set(profiles)):
                            indices = torch.tensor(
                                [i for i, value in enumerate(profiles)
                                 if value == profile], device=exact.device,
                            )
                            groups.append({
                                "profile": profile,
                                "checker": list(check_implementation(
                                    exact.index_select(0, indices),
                                    (output[0].index_select(0, indices),
                                     output[1].index_select(0, indices)),
                                )),
                            })
                        error = None
                    except Exception as caught:
                        torch.cuda.synchronize()
                        whole, groups, error = [False, "exception"], [], repr(caught)
                    row = {"oversample": oversample,
                           "iterations": iterations,
                           "band_shift": band_shift,
                           "whole_checker": whole,
                           "profile_checks": groups, "error": error}
                    rows.append(row)
                    print(json.dumps(row, indent=2), flush=True)
    finally:
        sub._e507_dense1024_leaf_eigh_skip_newton = ORIGINAL_FAST_LEAF
    result = {
        "experiment": "E1462 shifted oversampled children",
        "submission_sha256": EXPECTED,
        "variants": rows,
        "submission_sha256_at_finish": digest(),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
