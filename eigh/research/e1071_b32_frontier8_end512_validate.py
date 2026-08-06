"""E1071: parent and rotation gate for balanced frontier-8 through column 512."""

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
from research import e1070_b32_frontier8_window as window
from research import e929_mixed1024_wavefront_b32 as route


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = window.EXPECTED
OUTPUT = ROOT / "results/e1071_b32_frontier8_end512_validate.json"
NAME = "e1071_b32_continuous_frontier8_balanced_end512"
ORIGINAL = sub._e549_band32_to_tridiagonal_n1024
ROTATIONS = (17, 5907, 99173, 20260703, 3, 42, 123, 1729)


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


@functools.cache
def kernel():
    source, old_name = window.source_for(512)
    source = source.replace(old_name, NAME, 1)
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source, NAME), NAME)


@torch.no_grad()
def chase(matrix):
    output = matrix.clone()
    reflectors = torch.empty((matrix.shape[0], 1024, 32, 64), device=matrix.device)
    kernel().launch(
        (matrix.shape[0] * 4, 1, 1), (1024, 1, 1), (output, reflectors)
    )
    return output, reflectors


@contextmanager
def patched(candidate):
    sub._e549_band32_to_tridiagonal_n1024 = chase if candidate else ORIGINAL
    try:
        yield
    finally:
        sub._e549_band32_to_tridiagonal_n1024 = ORIGINAL


@torch.no_grad()
def parent(matrix, candidate):
    with patched(candidate):
        return sub.custom_kernel(matrix)


@torch.no_grad()
def validate(rotation):
    matrix = harness.matrix_for(rotation)
    band = route.common_band(matrix)
    reference_stage = ORIGINAL(band)
    candidate_stage = chase(band)
    output = parent(matrix, True)
    result = {
        "rotation": rotation,
        "band_batch": int(band.shape[0]),
        "matrix_bitwise": bool(torch.equal(reference_stage[0], candidate_stage[0])),
        "reflectors_bitwise": bool(
            torch.equal(reference_stage[1], candidate_stage[1])
        ),
        "checker": list(check_implementation(matrix, output)),
    }
    del matrix, band, reference_stage, candidate_stage, output
    return result


@torch.no_grad()
def main():
    if digest() != EXPECTED:
        raise RuntimeError(digest())
    matrix = harness.matrix_for()
    output = parent(matrix, True)
    actual_checker = list(check_implementation(matrix, output)); del output
    parent_timing = harness.paired(
        lambda: parent(matrix, False), lambda: parent(matrix, True), 24
    )
    rotations = []
    if actual_checker[0] and parent_timing["paired_saving_median_ms"] >= 0.25:
        for rotation in ROTATIONS:
            row = validate(rotation)
            rotations.append(row)
            print(row, flush=True)
    passed = (
        len(rotations) == len(ROTATIONS)
        and all(
            row["matrix_bitwise"]
            and row["reflectors_bitwise"]
            and row["checker"][0]
            for row in rotations
        )
    )
    result = {
        "experiment": "E1071 balanced frontier-8 end512 validation",
        "submission_sha256": EXPECTED,
        "actual_checker": actual_checker,
        "parent_timing": parent_timing,
        "rotations": rotations,
        "decision": "PROMOTE" if passed else "NO_GO",
        "submission_sha256_at_finish": digest(),
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
