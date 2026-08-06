"""E1442: restore child-boundary repair for the robust band route."""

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
OUTPUT = ROOT / "results/e1442_band_child_boundary_ablation.json"
ORIGINAL_FAST_LEAF = sub._e507_dense1024_leaf_eigh_skip_newton
ORIGINAL_BOUNDARY = sub._e204_rankdef_n96_eigh


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


@torch.no_grad()
def system_boundary(matrix):
    values, vectors = torch.linalg.eigh(matrix)
    return vectors, values


@contextmanager
def boundary_mode(mode):
    if mode == "identity":
        implementation = identity_boundary
    elif mode == "owned":
        implementation = ORIGINAL_BOUNDARY
    elif mode == "system":
        implementation = system_boundary
    else:
        raise ValueError(mode)
    sub._e204_rankdef_n96_eigh = implementation
    try:
        yield
    finally:
        sub._e204_rankdef_n96_eigh = ORIGINAL_BOUNDARY


@torch.no_grad()
def main():
    if digest() != EXPECTED:
        raise RuntimeError(digest())
    exact, profiles, _ = screen.exact_input_and_profiles()
    band_indices = [i for i, value in enumerate(profiles) if value == "band"]
    datasets = [("official_exact_band11", exact.index_select(
        0, torch.tensor(band_indices, device=exact.device)
    ).contiguous())]
    for batch, seed in ((4, 9943), (11, 17006), (16, 22051),
                        (16, 20276847)):
        datasets.append((
            f"band_b{batch}_s{seed}",
            generate_input(batch, 1024, 2, seed, "band"),
        ))
    sub._e507_dense1024_leaf_eigh_skip_newton = sub._dense1024_leaf_eigh
    rows = []
    try:
        for root_range in (9, 10, 12):
            for mode in ("identity", "owned", "system"):
                for label, data in datasets:
                    captures = []
                    try:
                        with boundary_mode(mode), candidate_policy(
                            root_range, captures
                        ):
                            output = owned.candidate(data, 20, 22, False)
                        checker = list(check_implementation(data, output))
                        failed_rows = []
                        for index in range(data.shape[0]):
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
                        "boundary": mode,
                        "dataset": label,
                        "batch": int(data.shape[0]),
                        "checker": checker,
                        "failed_rows": failed_rows,
                        "root_cross_max": (
                            max(captures[0]["cross_row_l1_relative"])
                            if captures else None
                        ),
                        "child_cross_max": (
                            max(captures[1]["cross_row_l1_relative"])
                            if len(captures) > 1 else None
                        ),
                        "error": error,
                    }
                    rows.append(row)
                    print(json.dumps(row, indent=2), flush=True)
    finally:
        sub._e507_dense1024_leaf_eigh_skip_newton = ORIGINAL_FAST_LEAF
        sub._e204_rankdef_n96_eigh = ORIGINAL_BOUNDARY
    result = {
        "experiment": "E1442 band child boundary ablation",
        "submission_sha256": EXPECTED,
        "cases": rows,
        "submission_sha256_at_finish": digest(),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
