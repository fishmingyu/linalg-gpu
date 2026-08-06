"""E1174: preserve the B32 reduction tree while producing two n512 rows/warp."""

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
EXPECTED = "33ea89e34b07b59bc3465f22c039d92b79b573cd5fff417c5248966471982b55"
OUTPUT = ROOT / "results/e1174_b32_n512_chain_dual_row.json"
NAME = "e1174_b32_n512_chain_dual_row"
ORIGINAL = sub._e214_band32_to_tridiagonal_n512


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def source():
    text = sub._e214_n512_cluster8_source().replace(
        sub._E214_N512_CLUSTER8_NAME, NAME, 1
    )
    old = r'''            for (int row = warp; row < length; row += warps) {
                float dot = 0.0f;
                for (int j = lane; j < bandwidth; j += 32) {
                    const float h_column = (j == 0 ? 1.0f : 0.0f)
                        - 2.0f * vectors[block - 1][j]
                            * vectors[block - 1][0];
                    dot += matrices[matrix_base
                        + (long long)(support_start + row) * n
                        + previous_start + j] * h_column;
                }
                dot = warp_sum(dot);
                if (lane == 0) vectors[block][row] = dot;
            }'''
    new = r'''            {
                const int half_lane = lane & 15;
                const int row = (warp << 1) + (lane >> 4);
                if (row < length) {
                    const int j0 = half_lane;
                    const int j1 = half_lane + 16;
                    const float v0 = vectors[block - 1][0];
                    const float h0 = (j0 == 0 ? 1.0f : 0.0f)
                        - 2.0f * vectors[block - 1][j0] * v0;
                    const float h1 = -2.0f * vectors[block - 1][j1] * v0;
                    const float term0 = __fmul_rn(
                        matrices[matrix_base
                            + (long long)(support_start + row) * n
                            + previous_start + j0], h0);
                    const float term1 = __fmul_rn(
                        matrices[matrix_base
                            + (long long)(support_start + row) * n
                            + previous_start + j1], h1);
                    float dot = __fadd_rn(term0, term1);
                    const unsigned mask = lane < 16
                        ? 0x0000ffffu : 0xffff0000u;
                    dot += __shfl_down_sync(mask, dot, 8, 16);
                    dot += __shfl_down_sync(mask, dot, 4, 16);
                    dot += __shfl_down_sync(mask, dot, 2, 16);
                    dot += __shfl_down_sync(mask, dot, 1, 16);
                    if (half_lane == 0) vectors[block][row] = dot;
                }
            }'''
    if text.count(old) != 1:
        raise RuntimeError(f"chain row anchor {text.count(old)}")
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
    equality = {
        "band_shape": list(band.shape),
        "matrix": bool(torch.equal(baseline[0], trial[0])),
        "reflectors": bool(torch.equal(baseline[1], trial[1])),
        "matrix_max_abs": float((baseline[0] - trial[0]).abs().amax()),
        "reflectors_max_abs": float(
            (baseline[1] - trial[1]).abs().amax()
        ),
        "matrix_nonfinite": int((~torch.isfinite(trial[0])).sum()),
        "reflectors_nonfinite": int((~torch.isfinite(trial[1])).sum()),
    }
    checker = list(check_implementation(data, parent(data, True)))
    stage = paired(lambda: ORIGINAL(band), lambda: chase(band), 24)
    parent_timing = None
    if (
        equality["matrix"]
        and equality["reflectors"]
        and checker[0]
        and stage["paired_saving_median_ms"] >= 0.05
    ):
        parent_timing = paired(
            lambda: parent(data, False), lambda: parent(data, True), 20
        )
    result = {
        "experiment": "E1174 exact dual-row n512 B32 chain reduction",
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
