"""E1196: keep only the authoritative lower B32 cross tile.

The production bulge chase reads, transforms, and writes both orientations of
each symmetric neighboring block.  Older one-tile experiments computed one
orientation but paid to transpose it back to the other global triangle.  This
variant makes the lower triangle authoritative throughout the chase: both
projections read the same padded shared tile, only the lower update is formed,
and no global mirror is written.  The final tridiagonal solve consumes the
diagonal and lower subdiagonal, so the stale upper triangle is intentionally
dead state.
"""

from __future__ import annotations

from contextlib import contextmanager
import functools
import hashlib
import json
from pathlib import Path

import torch

import submission as sub
from reference import check_implementation
from research import e1057_b32_publish_barrier as harness
from research import e929_mixed1024_wavefront_b32 as route


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "2ebe7feef61aa23885a7a45d19c4a285a01c1c61d67ad5dea816ad910783b25b"
OUTPUT = ROOT / "results/e1196_b32_lower_authoritative.json"
NAME = "e1196_b32_lower_authoritative"
ORIGINAL = sub._e549_band32_to_tridiagonal_n1024


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def candidate_source():
    source, old_name = harness.production_source()
    source = source.replace(old_name, NAME, 1)

    upper_shared = "    __shared__ float upper_tile[4][32][32];\n"
    lower_shared = "    __shared__ float lower_tile[4][32][32];"
    if source.count(upper_shared) != 1 or source.count(lower_shared) != 1:
        raise RuntimeError("cross shared layout changed")
    source = source.replace(upper_shared, "", 1).replace(
        lower_shared,
        "    __shared__ float lower_tile[4][32][33];",
        1,
    )

    upper_copy = r'''                    if (row < length && lane < prefetch_next_length) {
                        const int dst = __cvta_generic_to_shared(
                            &upper_tile[subgroup][row][lane]);
                        const float* src = matrices + matrix_base
                            + (long long)(support_start + row) * n
                            + prefetch_next_start + lane;
                        asm volatile(
                            "cp.async.ca.shared.global [%0], [%1], 4;"
                            :: "r"(dst), "l"(src));
                    }
'''
    if source.count(upper_copy) != 1:
        raise RuntimeError(f"upper copy anchor {source.count(upper_copy)}")
    source = source.replace(upper_copy, "", 1)

    upper_projection = r'''                    const float tile_value =
                        upper_tile[subgroup][row][j];
                    dot += tile_value * vectors[block + 1][j];'''
    lower_transpose_projection = r'''                    const float tile_value =
                        lower_tile[subgroup][j][row];
                    dot += tile_value * vectors[block + 1][j];'''
    if source.count(upper_projection) != 1:
        raise RuntimeError(
            f"upper projection anchor {source.count(upper_projection)}"
        )
    source = source.replace(
        upper_projection, lower_transpose_projection, 1
    )

    upper_update = r'''            for (int row = local_warp; row < length; row += local_warps) {
                for (int j = lane; j < next_length; j += 32) {
                    const float updated =
                        upper_tile[subgroup][row][j]
                        - 2.0f * vectors[block][row] * left_projection[subgroup][j]
                        - 2.0f * right_projection[subgroup][row] * vectors[block + 1][j]
                        + 4.0f * vectors[block][row] * cross_scalar
                            * vectors[block + 1][j];
                    matrices[matrix_base
                        + (long long)(support_start + row) * n
                        + next_start + j] = updated;
                }
            }
'''
    if source.count(upper_update) != 1:
        raise RuntimeError(f"upper update anchor {source.count(upper_update)}")
    source = source.replace(upper_update, "", 1)

    tail_upper_store = r'''                            matrices[matrix_base
                                + (long long)(support_start + j) * n
                                + tail_start] = updated;
'''
    if source.count(tail_upper_store) != 1:
        raise RuntimeError(
            f"tail upper store anchor {source.count(tail_upper_store)}"
        )
    source = source.replace(tail_upper_store, "", 1)

    if "upper_tile" in source:
        raise RuntimeError("live upper-tile reference remains")
    return source


@functools.cache
def kernel():
    return sub.CUDAKernel(sub._fast_nvrtc_compile(candidate_source(), NAME), NAME)


@torch.no_grad()
def chase(matrix):
    output = matrix.clone()
    reflectors = torch.empty(
        (matrix.shape[0], 1024, 32, 64), device=matrix.device
    )
    kernel().launch(
        (matrix.shape[0] * 4, 1, 1),
        (1024, 1, 1),
        (output, reflectors),
    )
    return output, reflectors


@contextmanager
def patched(value):
    sub._e549_band32_to_tridiagonal_n1024 = chase if value else ORIGINAL
    try:
        yield
    finally:
        sub._e549_band32_to_tridiagonal_n1024 = ORIGINAL


@torch.no_grad()
def parent(data, value):
    with patched(value):
        return sub.custom_kernel(data)


@torch.no_grad()
def main():
    if digest() != EXPECTED:
        raise RuntimeError(digest())
    data = harness.matrix_for()
    band = route.common_band(data)
    baseline = ORIGINAL(band)
    trial = chase(band)
    diagonal_base = baseline[0].diagonal(dim1=-2, dim2=-1)
    diagonal_trial = trial[0].diagonal(dim1=-2, dim2=-1)
    subdiagonal_base = torch.diagonal(
        baseline[0], offset=-1, dim1=-2, dim2=-1
    )
    subdiagonal_trial = torch.diagonal(
        trial[0], offset=-1, dim1=-2, dim2=-1
    )
    diagnostics = {
        "batch": int(band.shape[0]),
        "diagonal_max_abs": float(
            (diagonal_base - diagonal_trial).abs().amax()
        ),
        "subdiagonal_max_abs": float(
            (subdiagonal_base - subdiagonal_trial).abs().amax()
        ),
        "reflector_max_abs": float(
            (baseline[1] - trial[1]).abs().amax()
        ),
        "candidate_asymmetry_max_abs": float(
            (trial[0] - trial[0].mT).abs().amax()
        ),
        "nonfinite_matrix": int((~torch.isfinite(trial[0])).sum()),
        "nonfinite_reflectors": int((~torch.isfinite(trial[1])).sum()),
    }
    output = parent(data, True)
    checker = list(check_implementation(data, output))
    del output
    stage = harness.paired(lambda: ORIGINAL(band), lambda: chase(band), 24)
    parent_timing = None
    rotations = []
    if checker[0] and stage["paired_saving_median_ms"] >= 0.50:
        parent_timing = harness.paired(
            lambda: parent(data, False), lambda: parent(data, True), 24
        )
        if parent_timing["paired_saving_median_ms"] >= 0.30:
            for rotation in (17, 5907, 99173, 20260703, 3, 42, 123, 1729):
                rotated = harness.matrix_for(rotation)
                result = parent(rotated, True)
                rotations.append(
                    {
                        "rotation": rotation,
                        "checker": list(
                            check_implementation(rotated, result)
                        ),
                    }
                )
    result = {
        "experiment": "E1196 B32 authoritative lower cross tile",
        "submission_sha256": EXPECTED,
        "diagnostics": diagnostics,
        "checker": checker,
        "stage_timing": stage,
        "parent_timing": parent_timing,
        "rotations": rotations,
        "decision": (
            "PROMOTE"
            if len(rotations) == 8
            and all(row["checker"][0] for row in rotations)
            else "NO_GO"
        ),
        "submission_sha256_at_finish": digest(),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
