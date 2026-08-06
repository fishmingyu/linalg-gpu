"""E1100: single cross load/update with a coalesced shared transpose store."""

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
from research.e1099_b32_single_cross_tile import candidate_source as single_source


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "ef2d9471f2f9927546def89e3329c0f24fd4776b8952f97c7c71d318e2f0f5b7"
OUTPUT = ROOT / "results/e1100_b32_shared_transpose_store.json"
NAME = "e1100_b32_shared_transpose_store"
ORIGINAL = sub._e549_band32_to_tridiagonal_n1024


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def candidate_source():
    source = single_source().replace(
        "e1099_b32_single_symmetric_cross_tile", NAME, 1
    )
    stores = r'''                    matrices[matrix_base
                        + (long long)(support_start + row) * n
                        + next_start + j] = updated;
                    matrices[matrix_base
                        + (long long)(next_start + j) * n
                        + support_start + row] = updated;
'''
    staged = r'''                    matrices[matrix_base
                        + (long long)(support_start + row) * n
                        + next_start + j] = updated;
                    upper_tile[subgroup][row][j] = updated;
'''
    if source.count(stores) != 1:
        raise RuntimeError(f"mirrored stores {source.count(stores)}")
    source = source.replace(stores, staged, 1)
    anchor = r'''            }
            __syncthreads();
            if (diamond_first) {
'''
    copy = r'''            }
            __syncthreads();
            for (int row = local_warp; row < next_length; row += local_warps) {
                for (int j = lane; j < length; j += 32) {
                    matrices[matrix_base
                        + (long long)(next_start + row) * n
                        + support_start + j] =
                            upper_tile[subgroup][j][row];
                }
            }
            __syncthreads();
            if (diamond_first) {
'''
    if source.count(anchor) != 1:
        raise RuntimeError(f"cross tail {source.count(anchor)}")
    return source.replace(anchor, copy, 1)


@functools.cache
def kernel():
    return sub.CUDAKernel(sub._fast_nvrtc_compile(candidate_source(), NAME), NAME)


@torch.no_grad()
def chase(matrix):
    output = matrix.clone()
    reflectors = torch.empty((matrix.shape[0], 1024, 32, 64), device=matrix.device)
    kernel().launch((matrix.shape[0] * 4, 1, 1), (1024, 1, 1), (output, reflectors))
    return output, reflectors


@contextmanager
def patched(enabled):
    sub._e549_band32_to_tridiagonal_n1024 = chase if enabled else ORIGINAL
    try:
        yield
    finally:
        sub._e549_band32_to_tridiagonal_n1024 = ORIGINAL


@torch.no_grad()
def parent(matrix, enabled):
    with patched(enabled):
        return sub.custom_kernel(matrix)


@torch.no_grad()
def main():
    if digest() != EXPECTED:
        raise RuntimeError(digest())
    matrix = harness.matrix_for(); band = route.common_band(matrix)
    reference = ORIGINAL(band); trial = chase(band)
    equality = {
        "matrix_equal": bool(torch.equal(reference[0], trial[0])),
        "reflectors_equal": bool(torch.equal(reference[1], trial[1])),
        "matrix_max_abs": float((reference[0] - trial[0]).abs().amax()),
        "reflectors_max_abs": float((reference[1] - trial[1]).abs().amax()),
        "matrix_nonfinite": int((~torch.isfinite(trial[0])).sum()),
        "reflectors_nonfinite": int((~torch.isfinite(trial[1])).sum()),
    }
    stage = harness.paired(lambda: ORIGINAL(band), lambda: chase(band), 24)
    output = parent(matrix, True)
    checker = list(check_implementation(matrix, output)); del output
    parent_timing = None
    if checker[0] and stage["paired_saving_median_ms"] >= 0.10:
        parent_timing = harness.paired(
            lambda: parent(matrix, False), lambda: parent(matrix, True), 20
        )
    result = {
        "experiment": "E1100 B32 shared-transpose coalesced store",
        "submission_sha256": EXPECTED,
        "equality": equality,
        "stage_timing": stage,
        "parent_checker": checker,
        "parent_timing": parent_timing,
        "submission_sha256_at_finish": digest(),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
