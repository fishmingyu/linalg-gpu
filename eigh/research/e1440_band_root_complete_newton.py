"""E1440: test root complete-basis Newton on hard band seeds."""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
from pathlib import Path

import torch

import submission as sub
from reference import check_implementation, generate_input
from research import e1393_exact31_dense_owned_refresh as screen
from research import e1395_exact31_deeper_sign as owned
from research.e1411_rankdef_boundary_diagnostic import identity_boundary
from research.e1437_band_root_range_depth import candidate_policy


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = screen.EXPECTED
OUTPUT = ROOT / "results/e1440_band_root_complete_newton.json"
ORIGINAL_ROOT_COMPLETE = sub.compact_wy_orthogonalize_1024x384
ORIGINAL_FAST_LEAF = sub._e507_dense1024_leaf_eigh_skip_newton
ORIGINAL_BOUNDARY = sub._e204_rankdef_n96_eigh


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


@contextmanager
def root_complete_mode(mode):
    def wrapper(module, matrix, **kwargs):
        if mode == "system":
            return torch.linalg.qr(matrix, mode="complete")[0]
        kwargs["newton_steps"] = int(mode)
        kwargs["newton_precision"] = "highest"
        return ORIGINAL_ROOT_COMPLETE(module, matrix, **kwargs)

    sub.compact_wy_orthogonalize_1024x384 = wrapper
    try:
        yield
    finally:
        sub.compact_wy_orthogonalize_1024x384 = ORIGINAL_ROOT_COMPLETE


@torch.no_grad()
def main():
    if digest() != EXPECTED:
        raise RuntimeError(digest())
    cases = ((4, 9943), (11, 17006), (16, 22051), (16, 20276847))
    sub._e507_dense1024_leaf_eigh_skip_newton = sub._dense1024_leaf_eigh
    sub._e204_rankdef_n96_eigh = identity_boundary
    rows = []
    try:
        for root_range, mode in (
            (9, 0), (9, 1), (9, 2), (9, "system"),
            (10, 1), (10, "system"),
        ):
            for batch, seed in cases:
                data = generate_input(batch, 1024, 2, seed, "band")
                captures = []
                try:
                    with root_complete_mode(mode), candidate_policy(
                        root_range, captures
                    ):
                        output = owned.candidate(data, 20, 22, False)
                    checker = list(check_implementation(data, output))
                    failed_rows = []
                    for index in range(batch):
                        if not check_implementation(
                            data[index:index + 1],
                            (output[0][index:index + 1],
                             output[1][index:index + 1]),
                        )[0]:
                            failed_rows.append(index)
                    error = None
                except Exception as caught:
                    torch.cuda.synchronize()
                    checker = [False, "exception"]
                    failed_rows = []
                    error = repr(caught)
                row = {
                    "root_range": root_range,
                    "root_complete": mode,
                    "batch": batch,
                    "seed": seed,
                    "checker": checker,
                    "failed_rows": failed_rows,
                    "root_cross_max": (
                        max(captures[0]["cross_row_l1_relative"])
                        if captures else None
                    ),
                    "root_gram_max": (
                        max(captures[0]["gram_row_l1"])
                        if captures else None
                    ),
                    "error": error,
                }
                rows.append(row)
                print(json.dumps(row, indent=2), flush=True)
    finally:
        sub._e204_rankdef_n96_eigh = ORIGINAL_BOUNDARY
        sub._e507_dense1024_leaf_eigh_skip_newton = ORIGINAL_FAST_LEAF
    result = {
        "experiment": "E1440 band root complete Newton",
        "submission_sha256": EXPECTED,
        "cases": rows,
        "submission_sha256_at_finish": digest(),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
