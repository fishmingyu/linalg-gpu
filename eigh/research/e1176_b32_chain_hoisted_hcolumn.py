"""E1176: hoist each B32 Householder column into the existing producer barrier."""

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
OUTPUT = ROOT / "results/e1176_b32_chain_hoisted_hcolumn.json"
NAME = "e1176_b32_chain_hoisted_hcolumn"
ORIGINAL = sub._e549_band32_to_tridiagonal_n1024


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def source():
    text, old_name = harness.production_source()
    text = text.replace(old_name, NAME, 1)
    shared = "    __shared__ float chain_tile[2][32][32];"
    if text.count(shared) != 1:
        raise RuntimeError(f"shared anchor {text.count(shared)}")
    text = text.replace(
        shared,
        shared + "\n    __shared__ float chain_h[32];",
        1,
    )

    initial = r'''            vectors[0][i0] = x0;
            vectors[0][i1] = x1;'''
    initial_hoisted = initial + r'''
            const float h_v0 = __shfl_sync(0xffffffffu, x0, 0);
            chain_h[i0] = (i0 == 0 ? 1.0f : 0.0f)
                - 2.0f * x0 * h_v0;'''
    if text.count(initial) != 2:
        raise RuntimeError(f"initial vector anchor {text.count(initial)}")
    text = text.replace(initial, initial_hoisted)

    following = r'''                vectors[block][i0] = x0;
                vectors[block][i1] = x1;'''
    following_hoisted = following + r'''
                const float h_v0 = __shfl_sync(0xffffffffu, x0, 0);
                chain_h[i0] = (i0 == 0 ? 1.0f : 0.0f)
                    - 2.0f * x0 * h_v0;'''
    if text.count(following) != 2:
        raise RuntimeError(f"following vector anchor {text.count(following)}")
    text = text.replace(following, following_hoisted)

    old = r'''                    const float v0 = vectors[block - 1][0];
                    const float h0 = (j0 == 0 ? 1.0f : 0.0f)
                        - 2.0f * vectors[block - 1][j0] * v0;
                    const float h1 = -2.0f * vectors[block - 1][j1] * v0;'''
    new = r'''                    const float h0 = chain_h[j0];
                    const float h1 = chain_h[j1];'''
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
            for rotation in (17, 5907, 99173, 20260703):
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
        "experiment": "E1176 hoisted shared Householder B32 chain column",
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
