"""E1098: align resident B32 DSM ownership with contiguous row tiles."""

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
from research.e1097_b32_resident_compact_band import candidate_source as cyclic_source


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "ef2d9471f2f9927546def89e3329c0f24fd4776b8952f97c7c71d318e2f0f5b7"
OUTPUT = ROOT / "results/e1098_b32_resident_contiguous_band.json"
NAME = "e1098_b32_n1024_resident_contiguous_band"
ORIGINAL = sub._e549_band32_to_tridiagonal_n1024


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def candidate_source():
    source = cyclic_source().replace(
        "e1097_b32_n1024_resident_compact_band", NAME
    )
    replacements = (
        ("const int owner = row & 3;", "const int owner = row >> 8;"),
        ("(row >> 2) * PITCH", "(row & 255) * PITCH"),
        ("const int row = (local_row << 2) + rank;", "const int row = (rank << 8) + local_row;"),
    )
    for old, new in replacements:
        if old not in source:
            raise RuntimeError(old)
        source = source.replace(old, new)
    return source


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
        "matrix": bool(torch.equal(reference[0], trial[0])),
        "reflectors": bool(torch.equal(reference[1], trial[1])),
        "matrix_max_abs": float((reference[0] - trial[0]).abs().amax()),
        "reflectors_max_abs": float((reference[1] - trial[1]).abs().amax()),
    }
    stage = harness.paired(lambda: ORIGINAL(band), lambda: chase(band), 20)
    checker = None; parent_timing = None
    if equality["matrix"] and equality["reflectors"]:
        output = parent(matrix, True)
        checker = list(check_implementation(matrix, output)); del output
        if checker[0] and stage["paired_saving_median_ms"] >= 0.10:
            parent_timing = harness.paired(
                lambda: parent(matrix, False), lambda: parent(matrix, True), 20
            )
    result = {
        "experiment": "E1098 B32 resident contiguous-row DSM",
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
