"""E1180: conditional aligned 8-byte cp.async B32 chain loads."""

from __future__ import annotations

import json
from pathlib import Path

import submission as sub
from research import e1057_b32_publish_barrier as harness
from research import e1179_b32_chain_aligned_float4 as base


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results/e1180_b32_chain_aligned_float2.json"
NAME = "e1180_b32_chain_aligned_float2"


def source():
    text, old_name = harness.production_source()
    text = text.replace(old_name, NAME, 1)
    shared = "    __shared__ float chain_tile[2][32][32];"
    shared_new = "    __shared__ __align__(8) float chain_tile[2][32][34];"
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
    initial_float2 = r'''            {
                const int load_row = (warp << 1) + (lane >> 4);
                const int pair_lane = lane & 15;
                if (load_row < length) {
                    const int aligned_first = first_support & ~1;
                    const int load_col = pair_lane << 1;
                    const int dst = __cvta_generic_to_shared(
                        &chain_tile[1][load_row][load_col]);
                    const float* src = matrices + matrix_base
                        + (long long)(support_start + load_row) * n
                        + aligned_first + load_col;
                    asm volatile(
                        "cp.async.ca.shared.global [%0], [%1], 8;"
                        :: "r"(dst), "l"(src));
                    if ((first_support & 1) && pair_lane == 15) {
                        const int tail_dst = __cvta_generic_to_shared(
                            &chain_tile[1][load_row][32]);
                        asm volatile(
                            "cp.async.ca.shared.global [%0], [%1], 8;"
                            :: "r"(tail_dst), "l"(src + 2));
                    }
                }
            }'''
    if text.count(initial) != 2:
        raise RuntimeError(f"initial chain load anchor {text.count(initial)}")
    text = text.replace(initial, initial_float2)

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
    following_float2 = r'''                {
                    const int load_row = (warp << 1) + (lane >> 4);
                    const int pair_lane = lane & 15;
                    if (load_row < next_length) {
                        const int aligned_next = next_previous & ~1;
                        const int load_col = pair_lane << 1;
                        const int dst = __cvta_generic_to_shared(
                            &chain_tile[(block + 1) & 1][load_row][load_col]);
                        const float* src = matrices + matrix_base
                            + (long long)(next_support + load_row) * n
                            + aligned_next + load_col;
                        asm volatile(
                            "cp.async.ca.shared.global [%0], [%1], 8;"
                            :: "r"(dst), "l"(src));
                        if ((next_previous & 1) && pair_lane == 15) {
                            const int tail_dst = __cvta_generic_to_shared(
                                &chain_tile[(block + 1) & 1][load_row][32]);
                            asm volatile(
                                "cp.async.ca.shared.global [%0], [%1], 8;"
                                :: "r"(tail_dst), "l"(src + 2));
                        }
                    }
                }'''
    if text.count(following) != 2:
        raise RuntimeError(
            f"following chain load anchor {text.count(following)}"
        )
    text = text.replace(following, following_float2)

    j_anchor = r'''                    const int j0 = half_lane;
                    const int j1 = half_lane + 16;'''
    j_shifted = j_anchor + r'''
                    const int chain_shift = previous_start & 1;'''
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


def main():
    base.NAME = NAME
    base.OUTPUT = OUTPUT
    base.source = source
    base.kernel.cache_clear()
    base.main()
    result = json.loads(OUTPUT.read_text())
    result["experiment"] = "E1180 aligned float2 B32 chain tile cp.async"
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
