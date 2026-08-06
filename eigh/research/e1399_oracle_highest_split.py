"""E1399: oracle-center recursive split with IEEE/highest split arithmetic."""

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
from research.e1397_exact31_oracle_median_center import exact_stats
from research.e1398_oracle_split_phase_diagnostic import split_stats


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = screen.EXPECTED
OUTPUT = ROOT / "results/e1399_oracle_highest_split.json"
ORIGINAL_SPLIT = sub.spectral_split_fast_cholesky
CAPTURES = []


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


@contextmanager
def highest_oracle_splits():
    def wrapper(matrix, *args, **kwargs):
        kwargs["lanczos_stats_fn"] = exact_stats
        kwargs["center_mode"] = "lanczos"
        previous = torch.get_float32_matmul_precision()
        torch.set_float32_matmul_precision("highest")
        try:
            basis, children = ORIGINAL_SPLIT(matrix, *args, **kwargs)
        finally:
            torch.set_float32_matmul_precision(previous)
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
    for profile in ("band", "psd", "spectrum", "rankdef", "rowscale"):
        index = profiles.index(profile)
        data = exact[index:index + 1].contiguous()
        CAPTURES.clear()
        try:
            with highest_oracle_splits():
                output = owned.candidate(data, 20, 22, False)
            row = {
                "profile": profile,
                "checker": list(check_implementation(data, output)),
                "splits": CAPTURES.copy(),
                "finite": bool(torch.isfinite(output[0]).all() and
                               torch.isfinite(output[1]).all()),
                "error": None,
            }
        except Exception as error:
            torch.cuda.synchronize()
            row = {
                "profile": profile,
                "checker": [False, "exception"],
                "splits": CAPTURES.copy(),
                "finite": False,
                "error": repr(error),
            }
        rows.append(row)
        print(json.dumps(row, indent=2), flush=True)
    result = {
        "experiment": "E1399 oracle center plus highest split arithmetic",
        "submission_sha256": EXPECTED,
        "cases": rows,
        "submission_sha256_at_finish": digest(),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
