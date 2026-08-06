"""E1397: mathematical oracle for exact rank-balanced recursive splits."""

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


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = screen.EXPECTED
OUTPUT = ROOT / "results/e1397_exact31_oracle_median_center.json"
ORIGINAL_SPLIT = sub.spectral_split_fast_cholesky


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


@torch.no_grad()
def exact_stats(matrix, **_):
    values = torch.linalg.eigvalsh(matrix)
    n = matrix.shape[-1]
    median = 0.5 * (values[:, n // 2 - 1] + values[:, n // 2])
    return median, values[:, 0], values[:, -1]


@contextmanager
def oracle_center():
    def wrapper(*args, **kwargs):
        kwargs["lanczos_stats_fn"] = exact_stats
        kwargs["center_mode"] = "lanczos"
        return ORIGINAL_SPLIT(*args, **kwargs)
    sub.spectral_split_fast_cholesky = wrapper
    try:
        yield
    finally:
        sub.spectral_split_fast_cholesky = ORIGINAL_SPLIT


@torch.no_grad()
def candidate(data, root_sign, child_sign, low_precision):
    with oracle_center():
        return owned.candidate(
            data, root_sign, child_sign, low_precision
        )


@torch.no_grad()
def main():
    if digest() != EXPECTED:
        raise RuntimeError(digest())
    exact, profiles, counts = screen.exact_input_and_profiles()
    rows = []
    for config in ((16, 18, True), (20, 22, True), (24, 26, True),
                   (20, 22, False)):
        try:
            output = candidate(exact, *config)
            groups = []
            for profile in sorted(set(profiles)):
                indices = torch.tensor(
                    [i for i, value in enumerate(profiles) if value == profile],
                    device=exact.device,
                )
                local = (
                    output[0].index_select(0, indices),
                    output[1].index_select(0, indices),
                )
                groups.append({
                    "profile": profile,
                    "checker": list(check_implementation(
                        exact.index_select(0, indices), local
                    )),
                    "finite": bool(torch.isfinite(local[0]).all() and
                                   torch.isfinite(local[1]).all()),
                })
            row = {
                "root_sign": config[0],
                "child_sign": config[1],
                "low_precision_sign": config[2],
                "complete_checker": list(check_implementation(exact, output)),
                "profile_checks": groups,
                "error": None,
            }
            del output
        except Exception as error:
            torch.cuda.synchronize()
            row = {
                "root_sign": config[0],
                "child_sign": config[1],
                "low_precision_sign": config[2],
                "complete_checker": [False, "exception"],
                "profile_checks": [],
                "error": repr(error),
            }
        rows.append(row)
        print(json.dumps(row, indent=2), flush=True)
    result = {
        "experiment": "E1397 exact31 oracle median center",
        "submission_sha256": EXPECTED,
        "route_counts": counts,
        "variants": rows,
        "submission_sha256_at_finish": digest(),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
