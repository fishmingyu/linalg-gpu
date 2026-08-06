"""E1441: root-level boundary Rayleigh--Ritz oracle for hard band rows."""

from __future__ import annotations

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
OUTPUT = ROOT / "results/e1441_band_root_boundary_oracle.json"
ORIGINAL_FAST_LEAF = sub._e507_dense1024_leaf_eigh_skip_newton
ORIGINAL_BOUNDARY = sub._e204_rankdef_n96_eigh


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


@torch.no_grad()
def root_boundary(data, output, width):
    if width == 0:
        return output
    vectors, values = output
    begin, end = 512 - width, 512 + width
    window = vectors[:, :, begin:end]
    projected = window.mT @ data @ window
    local_values, rotation = torch.linalg.eigh(projected)
    repaired = vectors.clone()
    repaired[:, :, begin:end] = window @ rotation
    repaired_values = values.clone()
    repaired_values[:, begin:end] = local_values
    return repaired, repaired_values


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
    sub._e204_rankdef_n96_eigh = identity_boundary
    rows = []
    try:
        for label, data in datasets:
            captures = []
            with candidate_policy(6, captures):
                base = owned.candidate(data, 20, 22, False)
            for width in (0, 4, 8, 16, 24, 32, 48, 64):
                try:
                    output = root_boundary(data, base, width)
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
                    "dataset": label,
                    "batch": int(data.shape[0]),
                    "width": width,
                    "checker": checker,
                    "failed_rows": failed_rows,
                    "error": error,
                }
                rows.append(row)
                print(json.dumps(row, indent=2), flush=True)
    finally:
        sub._e204_rankdef_n96_eigh = ORIGINAL_BOUNDARY
        sub._e507_dense1024_leaf_eigh_skip_newton = ORIGINAL_FAST_LEAF
    result = {
        "experiment": "E1441 band root boundary oracle",
        "submission_sha256": EXPECTED,
        "cases": rows,
        "submission_sha256_at_finish": digest(),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
