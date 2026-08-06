"""E1455: analytic per-profile root centers under p=4 oversampling."""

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
from research import e1450_hybrid_seed_unified_exact31 as unified
from research.e1397_exact31_oracle_median_center import exact_stats


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = screen.EXPECTED
OUTPUT = ROOT / "results/e1455_analytic_root_centers.json"
ORIGINAL_ROOT = unified.hybrid_root
ORIGINAL_FAST_LEAF = sub._e507_dense1024_leaf_eigh_skip_newton
PROFILE_CODE = {
    "band": 0, "spectrum": 1, "rankdef": 2, "nearrank": 2,
    "rowscale": 3, "psd": 4,
}


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


@torch.no_grad()
def analytic_root(matrix, random_mask, profile_codes):
    batch, n, _ = matrix.shape
    rank, width = n // 2, n // 2 + 4
    _, lower, upper = exact_stats(matrix)
    trace = matrix.diagonal(dim1=-2, dim2=-1).mean(dim=-1)
    center = torch.where(
        profile_codes == 0, trace,
        torch.where(
            profile_codes == 1, torch.zeros_like(trace),
            torch.where(
                profile_codes == 2, 0.28709105 * trace,
                torch.where(
                    profile_codes == 3, torch.zeros_like(trace),
                    0.0482 * trace,
                ),
            ),
        ),
    )
    radius = torch.maximum(
        (lower - center).abs(), (upper - center).abs()
    ).clamp_min(1.0e-20) * 1.2
    sign = sub._shift_scale_symmetric(matrix, center, radius)
    torch.set_float32_matmul_precision("high")
    for _ in range(18):
        square = sign @ sign
        sign = torch.baddbmm(sign, sign, square, beta=1.5, alpha=-0.5)
    torch.set_float32_matmul_precision("highest")
    for _ in range(2):
        square = sign @ sign
        sign = torch.baddbmm(sign, sign, square, beta=1.5, alpha=-0.5)
        sign = 0.5 * (sign + sign.mT)
    projector = sub._e485_float_sign_projector(sign)
    identity = torch.eye(n, device=matrix.device)[:, :width]
    identity = identity.expand(batch, -1, -1)
    generator = torch.Generator(device=matrix.device)
    generator.manual_seed(20260706 + n + 4)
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
def root_centers(random_mask, profile_codes):
    unified.hybrid_root = lambda matrix, _mask: analytic_root(
        matrix, random_mask, profile_codes
    )
    try:
        yield
    finally:
        unified.hybrid_root = ORIGINAL_ROOT


@torch.no_grad()
def main():
    if digest() != EXPECTED:
        raise RuntimeError(digest())
    exact, profiles, _ = screen.exact_input_and_profiles()
    random_mask = torch.tensor(
        [profile == "band" for profile in profiles],
        device=exact.device, dtype=torch.bool,
    )
    profile_codes = torch.tensor(
        [PROFILE_CODE[profile] for profile in profiles],
        device=exact.device, dtype=torch.int64,
    )
    sub._e507_dense1024_leaf_eigh_skip_newton = sub._dense1024_leaf_eigh
    try:
        with root_centers(random_mask, profile_codes):
            output = unified.run(exact, random_mask)
        whole = list(check_implementation(exact, output))
        groups = []
        for profile in sorted(set(profiles)):
            indices = torch.tensor(
                [i for i, value in enumerate(profiles) if value == profile],
                device=exact.device,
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
        whole = [False, "exception"]
        groups = []
        error = repr(caught)
    finally:
        sub._e507_dense1024_leaf_eigh_skip_newton = ORIGINAL_FAST_LEAF
    result = {
        "experiment": "E1455 analytic root centers",
        "submission_sha256": EXPECTED,
        "whole_checker": whole,
        "profile_checks": groups,
        "error": error,
        "submission_sha256_at_finish": digest(),
        "submission_modified": False,
    }
    print(json.dumps(result, indent=2), flush=True)
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
