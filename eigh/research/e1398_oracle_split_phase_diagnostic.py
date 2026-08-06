"""E1398: localize oracle-center recursive failure to root or child split."""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
from pathlib import Path

import torch

import submission as sub
from research import e1393_exact31_dense_owned_refresh as screen
from research import e1395_exact31_deeper_sign as owned
from research.e1397_exact31_oracle_median_center import exact_stats


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = screen.EXPECTED
OUTPUT = ROOT / "results/e1398_oracle_split_phase_diagnostic.json"
ORIGINAL_SPLIT = sub.spectral_split_fast_cholesky
CAPTURES = []


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def split_stats(matrix, basis):
    n = matrix.shape[-1]
    rank = n // 2
    low, high = basis[:, :, :rank], basis[:, :, rank:]
    product = matrix @ high
    cross = low.mT @ product
    gram = basis.mT @ basis
    gram.diagonal(dim1=-2, dim2=-1).sub_(1.0)
    scale = matrix.abs().sum(dim=1).amax(dim=1).clamp_min(1.0e-30)
    return {
        "shape": list(matrix.shape),
        "cross_max_abs": [float(x) for x in cross.abs().amax(dim=(1, 2)).cpu()],
        "cross_row_l1_relative": [float(x) for x in (
            cross.abs().sum(dim=1).amax(dim=1) / scale
        ).cpu()],
        "gram_row_l1": [float(x) for x in
                        gram.abs().sum(dim=1).amax(dim=1).cpu()],
    }


@contextmanager
def capture_splits():
    def wrapper(matrix, *args, **kwargs):
        kwargs["lanczos_stats_fn"] = exact_stats
        kwargs["center_mode"] = "lanczos"
        basis, children = ORIGINAL_SPLIT(matrix, *args, **kwargs)
        CAPTURES.append(split_stats(matrix, basis))
        return basis, children
    sub.spectral_split_fast_cholesky = wrapper
    try:
        yield
    finally:
        sub.spectral_split_fast_cholesky = ORIGINAL_SPLIT


@torch.no_grad()
def main():
    if digest() != EXPECTED:
        raise RuntimeError(digest())
    exact, profiles, _ = screen.exact_input_and_profiles()
    rows = []
    for profile in ("band", "psd", "spectrum"):
        index = profiles.index(profile)
        data = exact[index:index + 1].contiguous()
        CAPTURES.clear()
        with capture_splits():
            output = owned.candidate(data, 20, 22, False)
        row = {
            "profile": profile,
            "splits": CAPTURES.copy(),
            "output_finite": bool(torch.isfinite(output[0]).all() and
                                  torch.isfinite(output[1]).all()),
        }
        rows.append(row)
        print(json.dumps(row, indent=2), flush=True)
    result = {
        "experiment": "E1398 oracle recursive split phase diagnostic",
        "submission_sha256": EXPECTED,
        "cases": rows,
        "submission_sha256_at_finish": digest(),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
