"""E1183: combine four exact rows/warp with an eight-warp chain barrier."""

from __future__ import annotations

import json
from pathlib import Path

from research import e1057_b32_publish_barrier as harness
from research import e1179_b32_chain_aligned_float4 as base


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "d6a457fb5bd5fca2907c39252215cd0dcebde8a551e78b51b90fd281958bbcd0"
OUTPUT = ROOT / "results/e1183_b32_quad_row_quarter_barrier.json"
NAME = "e1183_b32_quad_row_quarter_barrier"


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
                    const float h0 = chain_h[j0];
                    const float h1 = chain_h[j1];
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
                    const float term0 = __fmul_rn(
                        chain_tile[block & 1][row][j0], chain_h[j0]);
                    const float term1 = __fmul_rn(
                        chain_tile[block & 1][row][j1], chain_h[j1]);
                    const float term2 = __fmul_rn(
                        chain_tile[block & 1][row][j2], chain_h[j2]);
                    const float term3 = __fmul_rn(
                        chain_tile[block & 1][row][j3], chain_h[j3]);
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
    text = text.replace(dual, quad)
    old_barrier = ('if (warp < 16) asm volatile('
                   '"bar.sync 1, 512;" ::: "memory");')
    new_barrier = ('if (warp < 8) asm volatile('
                   '"bar.sync 1, 256;" ::: "memory");')
    if text.count(old_barrier) != 7:
        raise RuntimeError(f"barrier anchor {text.count(old_barrier)}")
    return text.replace(old_barrier, new_barrier)


def main():
    base.EXPECTED = EXPECTED
    base.NAME = NAME
    base.OUTPUT = OUTPUT
    base.source = source
    base.kernel.cache_clear()
    base.main()
    result = json.loads(OUTPUT.read_text())
    result["experiment"] = "E1183 quad-row B32 chain with quarter-CTA barrier"
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
