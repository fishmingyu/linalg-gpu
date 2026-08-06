"""E1396: screen rank-aware split centers for the 11-ms exact31 owned DAG."""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import statistics

import torch

import submission as sub
from reference import check_implementation
from research import e1393_exact31_dense_owned_refresh as screen
from research import e1395_exact31_deeper_sign as owned
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = screen.EXPECTED
OUTPUT = ROOT / "results/e1396_exact31_rank_aware_center.json"
MODES = ("secant", "zero_linear", "uniform_newton", "uniform_newton2")
ORIGINAL_SPLIT = sub.spectral_split_fast_cholesky


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


@contextmanager
def center_mode(mode):
    def wrapper(*args, **kwargs):
        kwargs["center_mode"] = mode
        return ORIGINAL_SPLIT(*args, **kwargs)
    sub.spectral_split_fast_cholesky = wrapper
    try:
        yield
    finally:
        sub.spectral_split_fast_cholesky = ORIGINAL_SPLIT


@torch.no_grad()
def candidate(data, mode):
    with center_mode(mode):
        return owned.candidate(data, 6, 8, True)


@torch.no_grad()
def elapsed(data, mode):
    clear_l2_cache()
    begin, end = torch.cuda.Event(True), torch.cuda.Event(True)
    begin.record(); output = candidate(data, mode); end.record(); end.synchronize()
    value = float(begin.elapsed_time(end)); del output
    return value


@torch.no_grad()
def main():
    if digest() != EXPECTED:
        raise RuntimeError(digest())
    exact, profiles, counts = screen.exact_input_and_profiles()
    rows = []
    for mode in MODES:
        try:
            output = candidate(exact, mode)
            groups = []
            for profile in sorted(set(profiles)):
                indices = torch.tensor(
                    [i for i, value in enumerate(profiles) if value == profile],
                    device=exact.device,
                )
                local_output = (
                    output[0].index_select(0, indices),
                    output[1].index_select(0, indices),
                )
                groups.append({
                    "profile": profile,
                    "checker": list(check_implementation(
                        exact.index_select(0, indices), local_output
                    )),
                    "finite": bool(torch.isfinite(local_output[0]).all() and
                                   torch.isfinite(local_output[1]).all()),
                })
            samples = [elapsed(exact, mode) for _ in range(3)]
            row = {
                "mode": mode,
                "complete_checker": list(check_implementation(exact, output)),
                "profile_checks": groups,
                "timing_median_ms": statistics.median(samples),
                "timing_samples_ms": samples,
                "error": None,
            }
            del output
        except Exception as error:
            torch.cuda.synchronize()
            row = {
                "mode": mode,
                "complete_checker": [False, "exception"],
                "profile_checks": [],
                "timing_median_ms": None,
                "timing_samples_ms": [],
                "error": repr(error),
            }
        rows.append(row)
        print(json.dumps(row, indent=2), flush=True)
    result = {
        "experiment": "E1396 exact31 rank-aware center modes",
        "submission_sha256": EXPECTED,
        "route_counts": counts,
        "variants": rows,
        "submission_sha256_at_finish": digest(),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
