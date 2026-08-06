"""E1173: four exact 8-lane B32 chain-row reductions per warp."""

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
OUTPUT = ROOT / "results/e1173_b32_chain_quad_row.json"
NAME = "e1173_b32_chain_quad_row"
ORIGINAL = sub._e549_band32_to_tridiagonal_n1024


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def source():
    text, old_name = harness.production_source()
    text = text.replace(old_name, NAME, 1)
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
    initial_quad = r'''            {
                const int load_row = (warp << 2) + (lane >> 3);
                const int load_col = lane & 7;
                if (load_row < length) {
                    const float* src = matrices + matrix_base
                        + (long long)(support_start + load_row) * n
                        + first_support + load_col;
                    #pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        const int dst = __cvta_generic_to_shared(
                            &chain_tile[1][load_row][load_col + q * 8]);
                        asm volatile(
                            "cp.async.ca.shared.global [%0], [%1], 4;"
                            :: "r"(dst), "l"(src + q * 8));
                    }
                }
            }'''
    if text.count(initial) != 2:
        raise RuntimeError(f"initial anchor {text.count(initial)}")
    text = text.replace(initial, initial_quad)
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
    following_quad = r'''                {
                    const int load_row = (warp << 2) + (lane >> 3);
                    const int load_col = lane & 7;
                    if (load_row < next_length) {
                        const float* src = matrices + matrix_base
                            + (long long)(next_support + load_row) * n
                            + next_previous + load_col;
                        #pragma unroll
                        for (int q = 0; q < 4; ++q) {
                            const int dst = __cvta_generic_to_shared(
                                &chain_tile[(block + 1) & 1]
                                           [load_row][load_col + q * 8]);
                            asm volatile(
                                "cp.async.ca.shared.global [%0], [%1], 4;"
                                :: "r"(dst), "l"(src + q * 8));
                        }
                    }
                }'''
    if text.count(following) != 2:
        raise RuntimeError(f"following anchor {text.count(following)}")
    text = text.replace(following, following_quad)
    dual = r'''            {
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
                        chain_tile[block & 1][row][j0], h0);
                    const float term1 = __fmul_rn(
                        chain_tile[block & 1][row][j1], h1);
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
    quad = r'''            {
                const int group_lane = lane & 7;
                const int row = (warp << 2) + (lane >> 3);
                if (row < length) {
                    const int j0 = group_lane;
                    const int j1 = group_lane + 16;
                    const int j2 = group_lane + 8;
                    const int j3 = group_lane + 24;
                    const float v0 = vectors[block - 1][0];
                    const float h0 = (j0 == 0 ? 1.0f : 0.0f)
                        - 2.0f * vectors[block - 1][j0] * v0;
                    const float h1 = -2.0f * vectors[block - 1][j1] * v0;
                    const float h2 = -2.0f * vectors[block - 1][j2] * v0;
                    const float h3 = -2.0f * vectors[block - 1][j3] * v0;
                    const float term0 = __fmul_rn(
                        chain_tile[block & 1][row][j0], h0);
                    const float term1 = __fmul_rn(
                        chain_tile[block & 1][row][j1], h1);
                    const float term2 = __fmul_rn(
                        chain_tile[block & 1][row][j2], h2);
                    const float term3 = __fmul_rn(
                        chain_tile[block & 1][row][j3], h3);
                    const float pair0 = __fadd_rn(term0, term1);
                    const float pair1 = __fadd_rn(term2, term3);
                    float dot = __fadd_rn(pair0, pair1);
                    const unsigned mask = 0x000000ffu << ((lane >> 3) * 8);
                    dot += __shfl_down_sync(mask, dot, 4, 8);
                    dot += __shfl_down_sync(mask, dot, 2, 8);
                    dot += __shfl_down_sync(mask, dot, 1, 8);
                    if (group_lane == 0) vectors[block][row] = dot;
                }
            }'''
    if text.count(dual) != 2:
        raise RuntimeError(f"dual compute anchor {text.count(dual)}")
    return text.replace(dual, quad)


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
def enabled(value):
    sub._e549_band32_to_tridiagonal_n1024 = chase if value else ORIGINAL
    try:
        yield
    finally:
        sub._e549_band32_to_tridiagonal_n1024 = ORIGINAL


@torch.no_grad()
def parent(data, value):
    with enabled(value):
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
        "reflectors_max_abs": float((baseline[1] - trial[1]).abs().amax()),
    }
    output = parent(matrix, True)
    checker = list(check_implementation(matrix, output))
    del output
    stage = harness.paired(lambda: ORIGINAL(band), lambda: chase(band), 24)
    parent_timing = None
    rotations = []
    if checker[0] and stage["paired_saving_median_ms"] >= 0.08:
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
                        "checker": list(check_implementation(rotated, result)),
                    }
                )
                del rotated, result
    result = {
        "experiment": "E1173 B32 quad-row chain reduction",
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
