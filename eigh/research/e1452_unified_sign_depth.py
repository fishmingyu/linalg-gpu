"""E1452: reduce sign depth after p=2 oversampling protects boundary clusters."""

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
OUTPUT = ROOT / "results/e1452_unified_sign_depth.json"
ORIGINAL_ROOT = unified.hybrid_root
ORIGINAL_FAST_LEAF = sub._e507_dense1024_leaf_eigh_skip_newton


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


@torch.no_grad()
def configured_root(matrix, random_mask, sign_steps):
    batch, n, _ = matrix.shape
    rank, width = n // 2, n // 2 + 2
    median, lower, upper = exact_stats(matrix)
    radius = torch.maximum(
        (lower - median).abs(), (upper - median).abs()
    ).clamp_min(1.0e-20) * 1.2
    sign = sub._shift_scale_symmetric(matrix, median, radius)
    for _ in range(sign_steps):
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
def sign_depth(steps):
    unified.hybrid_root = lambda matrix, mask: configured_root(
        matrix, mask, steps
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
        for steps in (4, 6, 8, 10, 12, 14, 16, 18, 20):
            try:
                with sign_depth(steps):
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
            row = {"sign_steps": steps, "whole_checker": whole,
                   "profile_checks": groups, "error": error}
            rows.append(row)
            print(json.dumps(row, indent=2), flush=True)
    finally:
        sub._e507_dense1024_leaf_eigh_skip_newton = ORIGINAL_FAST_LEAF
    result = {
        "experiment": "E1452 unified exact31 sign depth",
        "submission_sha256": EXPECTED,
        "variants": rows,
        "submission_sha256_at_finish": digest(),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
