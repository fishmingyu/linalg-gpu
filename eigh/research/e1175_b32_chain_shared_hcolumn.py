"""E1175: compute the shared Householder column once per dual-row warp."""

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
EXPECTED = "33ea89e34b07b59bc3465f22c039d92b79b573cd5fff417c5248966471982b55"
OUTPUT = ROOT / "results/e1175_b32_chain_shared_hcolumn.json"
NAME = "e1175_b32_chain_shared_hcolumn"
ORIGINAL = sub._e549_band32_to_tridiagonal_n1024


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def source():
    text, old_name = harness.production_source()
    text = text.replace(old_name, NAME, 1)
    old = r'''                    const float v0 = vectors[block - 1][0];
                    const float h0 = (j0 == 0 ? 1.0f : 0.0f)
                        - 2.0f * vectors[block - 1][j0] * v0;
                    const float h1 = -2.0f * vectors[block - 1][j1] * v0;'''
    new = r'''                    float h0_owner = 0.0f;
                    float h1_owner = 0.0f;
                    if (lane < 16) {
                        const float v0 = vectors[block - 1][0];
                        h0_owner = (j0 == 0 ? 1.0f : 0.0f)
                            - 2.0f * vectors[block - 1][j0] * v0;
                        h1_owner = -2.0f
                            * vectors[block - 1][j1] * v0;
                    }
                    const float h0 = __shfl_sync(
                        0xffffffffu, h0_owner, half_lane);
                    const float h1 = __shfl_sync(
                        0xffffffffu, h1_owner, half_lane);'''
    if text.count(old) != 2:
        raise RuntimeError(f"dual-row h-column anchor {text.count(old)}")
    return text.replace(old, new)


@functools.cache
def kernel():
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source(), NAME), NAME)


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
    matrix = harness.matrix_for()
    band = route.common_band(matrix)
    baseline = ORIGINAL(band)
    trial = chase(band)
    equality = {
        "matrix": bool(torch.equal(baseline[0], trial[0])),
        "reflectors": bool(torch.equal(baseline[1], trial[1])),
        "matrix_max_abs": float((baseline[0] - trial[0]).abs().amax()),
        "reflectors_max_abs": float(
            (baseline[1] - trial[1]).abs().amax()
        ),
        "matrix_nonfinite": int((~torch.isfinite(trial[0])).sum()),
        "reflectors_nonfinite": int((~torch.isfinite(trial[1])).sum()),
    }
    output = parent(matrix, True)
    checker = list(check_implementation(matrix, output))
    del output
    stage = harness.paired(lambda: ORIGINAL(band), lambda: chase(band), 24)
    parent_timing = None
    rotations = []
    if (
        equality["matrix"]
        and equality["reflectors"]
        and checker[0]
        and stage["paired_saving_median_ms"] >= 0.10
    ):
        parent_timing = harness.paired(
            lambda: parent(matrix, False), lambda: parent(matrix, True), 20
        )
        if parent_timing["paired_saving_median_ms"] >= 0.05:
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
                del rotated, result
    result = {
        "experiment": "E1175 shared Householder column in dual-row B32 chain",
        "submission_sha256": EXPECTED,
        "equality": equality,
        "checker": checker,
        "stage_timing": stage,
        "parent_timing": parent_timing,
        "rotations": rotations,
        "submission_sha256_at_finish": digest(),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
