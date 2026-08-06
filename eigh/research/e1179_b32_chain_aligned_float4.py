"""E1179: aligned 16-byte cp.async loads for the dual-row B32 chain tile."""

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
EXPECTED = "6108e052b54bd70b11c80d0368f4ca456f1b7bdbac696160ac8d19b8b9f520c1"
OUTPUT = ROOT / "results/e1179_b32_chain_aligned_float4.json"
NAME = "e1179_b32_chain_aligned_float4"
ORIGINAL = sub._e549_band32_to_tridiagonal_n1024


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def source():
    text, old_name = harness.production_source()
    text = text.replace(old_name, NAME, 1)
    shared = "    __shared__ float chain_tile[2][32][32];"
    shared_new = "    __shared__ __align__(16) float chain_tile[2][32][36];"
    if text.count(shared) != 1:
        raise RuntimeError(f"chain shared anchor {text.count(shared)}")
    text = text.replace(shared, shared_new, 1)

    initial = r'''            {
                const int load_row = (warp << 1) + (lane >> 4);
                const int load_col = lane & 15;
                if (load_row < length) {
                    const int dst0 = __cvta_generic_to_shared(
                        &chain_tile[1][load_row][load_col]);
                    const int dst1 = __cvta_generic_to_shared(
                        &chain_tile[1][load_row][load_col + 16]);
                    const float* src = matrices + matrix_base
                        + (long long)(support_start + load_row) * n
                        + first_support + load_col;
                    asm volatile(
                        "cp.async.ca.shared.global [%0], [%1], 4;"
                        :: "r"(dst0), "l"(src));
                    asm volatile(
                        "cp.async.ca.shared.global [%0], [%1], 4;"
                        :: "r"(dst1), "l"(src + 16));
                }
            }'''
    initial_float4 = r'''            {
                const int load_row = (warp << 1) + (lane >> 4);
                const int vector_lane = lane & 15;
                if (load_row < length && vector_lane < 9) {
                    const int aligned_first = first_support & ~3;
                    const int load_col = vector_lane << 2;
                    const int dst = __cvta_generic_to_shared(
                        &chain_tile[1][load_row][load_col]);
                    const float* src = matrices + matrix_base
                        + (long long)(support_start + load_row) * n
                        + aligned_first + load_col;
                    asm volatile(
                        "cp.async.ca.shared.global [%0], [%1], 16;"
                        :: "r"(dst), "l"(src));
                }
            }'''
    if text.count(initial) != 2:
        raise RuntimeError(f"initial chain load anchor {text.count(initial)}")
    text = text.replace(initial, initial_float4)

    following = r'''                {
                    const int load_row = (warp << 1) + (lane >> 4);
                    const int load_col = lane & 15;
                    if (load_row < next_length) {
                        const int dst0 = __cvta_generic_to_shared(
                            &chain_tile[(block + 1) & 1][load_row][load_col]);
                        const int dst1 = __cvta_generic_to_shared(
                            &chain_tile[(block + 1) & 1][load_row][load_col + 16]);
                        const float* src = matrices + matrix_base
                            + (long long)(next_support + load_row) * n
                            + next_previous + load_col;
                        asm volatile(
                            "cp.async.ca.shared.global [%0], [%1], 4;"
                            :: "r"(dst0), "l"(src));
                        asm volatile(
                            "cp.async.ca.shared.global [%0], [%1], 4;"
                            :: "r"(dst1), "l"(src + 16));
                    }
                }'''
    following_float4 = r'''                {
                    const int load_row = (warp << 1) + (lane >> 4);
                    const int vector_lane = lane & 15;
                    if (load_row < next_length && vector_lane < 9) {
                        const int aligned_next = next_previous & ~3;
                        const int load_col = vector_lane << 2;
                        const int dst = __cvta_generic_to_shared(
                            &chain_tile[(block + 1) & 1][load_row][load_col]);
                        const float* src = matrices + matrix_base
                            + (long long)(next_support + load_row) * n
                            + aligned_next + load_col;
                        asm volatile(
                            "cp.async.ca.shared.global [%0], [%1], 16;"
                            :: "r"(dst), "l"(src));
                    }
                }'''
    if text.count(following) != 2:
        raise RuntimeError(
            f"following chain load anchor {text.count(following)}"
        )
    text = text.replace(following, following_float4)

    j_anchor = r'''                    const int j0 = half_lane;
                    const int j1 = half_lane + 16;'''
    j_shifted = j_anchor + r'''
                    const int chain_shift = previous_start & 3;'''
    if text.count(j_anchor) != 2:
        raise RuntimeError(f"chain index anchor {text.count(j_anchor)}")
    text = text.replace(j_anchor, j_shifted)
    load0 = "chain_tile[block & 1][row][j0]"
    load1 = "chain_tile[block & 1][row][j1]"
    if text.count(load0) != 2 or text.count(load1) != 2:
        raise RuntimeError(
            f"chain compute anchors {text.count(load0)} {text.count(load1)}"
        )
    return text.replace(
        load0, "chain_tile[block & 1][row][chain_shift + j0]"
    ).replace(
        load1, "chain_tile[block & 1][row][chain_shift + j1]"
    )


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
            lambda: parent(matrix, False), lambda: parent(matrix, True), 32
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
        "experiment": "E1179 aligned float4 B32 chain tile cp.async",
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
