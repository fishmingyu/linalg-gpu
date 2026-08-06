"""E1456: upward-biased trace center plus oversampling for band roots."""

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
from research import e1450_hybrid_seed_unified_exact31 as unified
from research.e1397_exact31_oracle_median_center import exact_stats


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = screen.EXPECTED
OUTPUT = ROOT / "results/e1456_band_trace_center_shift.json"
ORIGINAL_ROOT = unified.hybrid_root
ORIGINAL_FAST_LEAF = sub._e507_dense1024_leaf_eigh_skip_newton


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


@torch.no_grad()
def band_root(matrix, oversample, shift):
    batch, n, _ = matrix.shape
    rank, width = n // 2, n // 2 + oversample
    _, lower, upper = exact_stats(matrix)
    trace = matrix.diagonal(dim1=-2, dim2=-1).mean(dim=-1)
    center = trace + shift * (upper - lower) / float(n)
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
    generator = torch.Generator(device=matrix.device)
    generator.manual_seed(20260706 + n + oversample)
    low = torch.randn(
        (batch, n, width), device=matrix.device, dtype=matrix.dtype,
        generator=generator,
    ) / math.sqrt(float(n))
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
def root_config(oversample, shift):
    unified.hybrid_root = lambda matrix, _mask: band_root(
        matrix, oversample, shift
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
    indices = [i for i, value in enumerate(profiles) if value == "band"]
    datasets = [("official_exact_band11", exact.index_select(
        0, torch.tensor(indices, device=exact.device)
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
        for oversample in (4, 8, 12):
            for shift in (0.0, 1.0, 2.0, 3.0, 4.0):
                for label, data in datasets:
                    mask = torch.ones(
                        data.shape[0], device=data.device, dtype=torch.bool
                    )
                    try:
                        with root_config(oversample, shift):
                            output = unified.run(data, mask)
                        checker = list(check_implementation(data, output))
                        error = None
                    except Exception as caught:
                        torch.cuda.synchronize()
                        checker = [False, "exception"]
                        error = repr(caught)
                    row = {
                        "oversample": oversample,
                        "shift": shift,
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
        "experiment": "E1456 band trace center shift",
        "submission_sha256": EXPECTED,
        "cases": rows,
        "submission_sha256_at_finish": digest(),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
