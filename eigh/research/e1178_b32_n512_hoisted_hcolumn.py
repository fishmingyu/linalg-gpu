"""E1178: hoist the n512 B32 Householder column across all producer warps."""

from __future__ import annotations

from contextlib import contextmanager
import functools
import hashlib
import json
from pathlib import Path

import torch

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.e1057_b32_publish_barrier import paired


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "6108e052b54bd70b11c80d0368f4ca456f1b7bdbac696160ac8d19b8b9f520c1"
OUTPUT = ROOT / "results/e1178_b32_n512_hoisted_hcolumn.json"
NAME = "e1178_b32_n512_hoisted_hcolumn"
ORIGINAL = sub._e214_band32_to_tridiagonal_n512


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def source():
    text = sub._e214_n512_cluster8_source().replace(
        sub._E214_N512_CLUSTER8_NAME, NAME, 1
    )
    shared = "    __shared__ float vectors[max_blocks][storage_band];"
    if text.count(shared) != 1:
        raise RuntimeError(f"shared anchor {text.count(shared)}")
    text = text.replace(
        shared, shared + "\n    __shared__ float chain_h[32];", 1
    )
    initial = r'''            vectors[0][i0] = x0;
            vectors[0][i1] = x1;'''
    initial_h = initial + r'''
            const float h_v0 = __shfl_sync(0xffffffffu, x0, 0);
            chain_h[i0] = (i0 == 0 ? 1.0f : 0.0f)
                - 2.0f * x0 * h_v0;'''
    if text.count(initial) != 1:
        raise RuntimeError(f"initial vector anchor {text.count(initial)}")
    text = text.replace(initial, initial_h, 1)
    following = r'''                vectors[block][i0] = x0;
                vectors[block][i1] = x1;'''
    following_h = following + r'''
                const float h_v0 = __shfl_sync(0xffffffffu, x0, 0);
                chain_h[i0] = (i0 == 0 ? 1.0f : 0.0f)
                    - 2.0f * x0 * h_v0;'''
    if text.count(following) != 1:
        raise RuntimeError(f"following vector anchor {text.count(following)}")
    text = text.replace(following, following_h, 1)
    old = r'''                    const float h_column = (j == 0 ? 1.0f : 0.0f)
                        - 2.0f * vectors[block - 1][j]
                            * vectors[block - 1][0];'''
    new = r'''                    const float h_column = chain_h[j];'''
    if text.count(old) != 1:
        raise RuntimeError(f"h-column anchor {text.count(old)}")
    return text.replace(old, new, 1)


@functools.cache
def kernel():
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source(), NAME), NAME)


@torch.no_grad()
def chase(matrix):
    output = matrix.clone()
    reflectors = torch.empty(
        (matrix.shape[0], 512, 16, 64), device=matrix.device
    )
    kernel().launch(
        (matrix.shape[0] * 8, 1, 1),
        (512, 1, 1),
        (output, reflectors),
    )
    return output, reflectors


@contextmanager
def patched(value):
    sub._e214_band32_to_tridiagonal_n512 = chase if value else ORIGINAL
    try:
        yield
    finally:
        sub._e214_band32_to_tridiagonal_n512 = ORIGINAL


@torch.no_grad()
def parent(data, value):
    with patched(value):
        return sub.custom_kernel(data)


@torch.no_grad()
def capture_band(data):
    captured = []

    def capture(matrix):
        captured.append(matrix.detach().clone())
        return ORIGINAL(matrix)

    sub._e214_band32_to_tridiagonal_n512 = capture
    try:
        output = sub.custom_kernel(data)
        del output
        torch.cuda.synchronize()
    finally:
        sub._e214_band32_to_tridiagonal_n512 = ORIGINAL
    if len(captured) != 1:
        raise RuntimeError(len(captured))
    return captured[0]


def active_reflector_mask(device):
    mask = torch.zeros((512, 16, 64), device=device, dtype=torch.bool)
    for column in range(510):
        remaining = 512 - column - 2
        blocks = (remaining + 31) // 32
        mask[column, :blocks] = True
    return mask


@torch.no_grad()
def main():
    if digest() != EXPECTED:
        raise RuntimeError(digest())
    data = generate_input(
        640, 512, 2, benchmark_input_seed(770001), "mixed"
    )
    band = capture_band(data)
    baseline = ORIGINAL(band)
    trial = chase(band)
    active = active_reflector_mask(band.device)[None].expand(
        band.shape[0], -1, -1, -1
    )
    baseline_active = baseline[1][active]
    trial_active = trial[1][active]
    equality = {
        "band_shape": list(band.shape),
        "matrix": bool(torch.equal(baseline[0], trial[0])),
        "active_reflectors": bool(
            torch.equal(baseline_active, trial_active)
        ),
        "matrix_max_abs": float((baseline[0] - trial[0]).abs().amax()),
        "active_reflectors_max_abs": float(
            (baseline_active - trial_active).abs().amax()
        ),
        "matrix_nonfinite": int((~torch.isfinite(trial[0])).sum()),
        "active_reflectors_nonfinite": int(
            (~torch.isfinite(trial_active)).sum()
        ),
    }
    checker = list(check_implementation(data, parent(data, True)))
    stage = paired(lambda: ORIGINAL(band), lambda: chase(band), 24)
    parent_timing = None
    if (
        equality["matrix"]
        and equality["active_reflectors"]
        and checker[0]
        and stage["paired_saving_median_ms"] >= 0.05
    ):
        parent_timing = paired(
            lambda: parent(data, False), lambda: parent(data, True), 32
        )
    result = {
        "experiment": "E1178 hoisted n512 B32 Householder chain column",
        "submission_sha256": EXPECTED,
        "equality": equality,
        "checker": checker,
        "stage_timing": stage,
        "parent_timing": parent_timing,
        "submission_sha256_at_finish": digest(),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
