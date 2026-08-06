"""E1454: recover margin for TF32-heavy sign via p/range co-design."""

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
OUTPUT = ROOT / "results/e1454_unified_p_range_precision.json"
ORIGINAL_ROOT = unified.hybrid_root
ORIGINAL_FAST_LEAF = sub._e507_dense1024_leaf_eigh_skip_newton


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


@torch.no_grad()
def configured_root(matrix, random_mask, oversample, iterations,
                    tf32_steps, ieee_steps):
    batch, n, _ = matrix.shape
    rank, width = n // 2, n // 2 + oversample
    median, lower, upper = exact_stats(matrix)
    radius = torch.maximum(
        (lower - median).abs(), (upper - median).abs()
    ).clamp_min(1.0e-20) * 1.2
    sign = sub._shift_scale_symmetric(matrix, median, radius)
    torch.set_float32_matmul_precision("high")
    for _ in range(tf32_steps):
        square = sign @ sign
        sign = torch.baddbmm(sign, sign, square, beta=1.5, alpha=-0.5)
    torch.set_float32_matmul_precision("highest")
    for _ in range(ieee_steps):
        square = sign @ sign
        sign = torch.baddbmm(sign, sign, square, beta=1.5, alpha=-0.5)
        sign = 0.5 * (sign + sign.mT)
    projector = sub._e485_float_sign_projector(sign)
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
    children = torch.cat((
        transformed[:, :rank, :rank], transformed[:, rank:, rank:]
    ), dim=0).contiguous()
    return basis, children


@contextmanager
def root_config(oversample, iterations, tf32_steps, ieee_steps):
    unified.hybrid_root = lambda matrix, mask: configured_root(
        matrix, mask, oversample, iterations, tf32_steps, ieee_steps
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
    sub._e507_dense1024_leaf_eigh_skip_newton = sub._dense1024_leaf_eigh
    rows = []
    try:
        for tf32_steps, ieee_steps in ((20, 0), (18, 2), (8, 12)):
            for oversample in (2, 4, 8):
                for iterations in (2, 3, 4):
                    try:
                        with root_config(
                            oversample, iterations, tf32_steps, ieee_steps
                        ):
                            output = unified.run(exact, random_mask)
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
                        whole = [False, "exception"]
                        groups = []
                        error = repr(caught)
                    row = {
                        "tf32_steps": tf32_steps,
                        "ieee_steps": ieee_steps,
                        "oversample": oversample,
                        "iterations": iterations,
                        "whole_checker": whole,
                        "profile_checks": groups,
                        "error": error,
                    }
                    rows.append(row)
                    print(json.dumps(row, indent=2), flush=True)
    finally:
        sub._e507_dense1024_leaf_eigh_skip_newton = ORIGINAL_FAST_LEAF
    result = {
        "experiment": "E1454 unified p/range/sign precision",
        "submission_sha256": EXPECTED,
        "variants": rows,
        "submission_sha256_at_finish": digest(),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
