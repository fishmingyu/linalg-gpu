"""Standalone n=4096 adjacent-state FP4 pack cost/correctness gate.

This materializes the two interleaved operands used by the proposed fifth
Jacobi wave:

    A = [L4, L4-L3]
    B = [L4-L3, L3]

For every original K128 block, each operand occupies 128 bytes per row.
Each K32 component uses one power-of-two UE8M0 scale shared across a
128-row group.  Only output row blocks 20..31 are packed because the
production head remains FP16.
"""

from __future__ import annotations

import argparse
import statistics
import sys
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "research"))

import submission as s
from reference import generate_input
import oracle_n4096_local_differential_wave_gpu1 as differential


triton = s.triton
tl = s.tl

N = 4096
BLOCK = 128
GROUP = 32
PACKED_GROUP = GROUP // 2
CUTOFF = 20
TAIL_BLOCKS = N // BLOCK - CUTOFF
K_GROUPS = N // GROUP
BLOCK_T = tl.constexpr(BLOCK)
GROUP_T = tl.constexpr(GROUP)
PACKED_GROUP_T = tl.constexpr(PACKED_GROUP)


@triton.jit
def _pack_e2_pair(low, high):
    return tl.inline_asm_elementwise(
        """
        {
            .reg .b8 value;
            cvt.rn.satfinite.e2m1x2.f32 value, $2, $1;
            cvt.u32.u8 $0, value;
        }
        """,
        "=r,f,f",
        [low, high],
        dtype=tl.int32,
        is_pure=True,
        pack=1,
    ).to(tl.uint8)


@triton.jit
def _power2_scale(low, high):
    magnitude = tl.maximum(tl.abs(low), tl.abs(high))
    row_maximum = tl.max(magnitude, axis=1)
    maximum = tl.max(row_maximum, axis=0)
    safe = tl.maximum(maximum * (1.0 / 6.0), 1.1754943508222875e-38)
    exponent = tl.ceil(tl.log2(safe)).to(tl.int32)
    exponent = tl.where(maximum > 0.0, exponent, 0)
    return tl.exp2(exponent.to(tl.float32)), exponent


@triton.jit
def _pack_n4096_differential_fp4_root(
    previous,
    current,
    packed_a,
    packed_b,
    scales_a,
    scales_b,
    n: tl.constexpr,
    TAIL_BLOCKS: tl.constexpr,
    K_GROUPS: tl.constexpr,
    CUTOFF: tl.constexpr,
):
    task = tl.program_id(0)
    group = task % K_GROUPS
    outer = task // K_GROUPS
    tail_row_block = outer % TAIL_BLOCKS
    matrix = outer // TAIL_BLOCKS
    row_block = tail_row_block + CUTOFF
    k_block = group // 4
    subgroup = group % 4

    rows = tl.arange(0, BLOCK_T)
    pairs = tl.arange(0, PACKED_GROUP_T)
    columns0 = group * GROUP_T + 2 * pairs
    columns1 = columns0 + 1
    base = matrix * n * n
    row_indices = row_block * BLOCK_T + rows
    offsets0 = (
        base + row_indices[:, None] * n + columns0[None, :]
    )
    offsets1 = (
        base + row_indices[:, None] * n + columns1[None, :]
    )
    current0 = tl.load(current + offsets0).to(tl.float32)
    current1 = tl.load(current + offsets1).to(tl.float32)
    previous0 = tl.load(previous + offsets0).to(tl.float32)
    previous1 = tl.load(previous + offsets1).to(tl.float32)
    delta0 = current0 - previous0
    delta1 = current1 - previous1

    current_scale, current_exponent = _power2_scale(
        current0, current1
    )
    delta_scale, delta_exponent = _power2_scale(delta0, delta1)
    previous_scale, previous_exponent = _power2_scale(
        previous0, previous1
    )
    current_packed = _pack_e2_pair(
        current0 / current_scale, current1 / current_scale
    )
    delta_packed = _pack_e2_pair(
        delta0 / delta_scale, delta1 / delta_scale
    )
    previous_packed = _pack_e2_pair(
        previous0 / previous_scale, previous1 / previous_scale
    )

    packed_base = (
        (matrix * TAIL_BLOCKS * BLOCK_T + tail_row_block * BLOCK_T)
        * n
    )
    packed_rows = packed_base + rows[:, None] * n
    byte_start = (
        k_block * BLOCK_T + subgroup * PACKED_GROUP_T
    )
    packed_offsets = packed_rows + byte_start + pairs[None, :]
    tl.store(packed_a + packed_offsets, current_packed)
    tl.store(packed_a + packed_offsets + 64, delta_packed)
    tl.store(packed_b + packed_offsets, delta_packed)
    tl.store(packed_b + packed_offsets + 64, previous_packed)

    scale_base = (
        (matrix * TAIL_BLOCKS + tail_row_block)
        * (n // BLOCK_T)
        + k_block
    ) * 8
    scale_slot = scale_base + subgroup
    tl.store(
        scales_a + scale_slot,
        (current_exponent + 127).to(tl.uint8),
    )
    tl.store(
        scales_a + scale_slot + 4,
        (delta_exponent + 127).to(tl.uint8),
    )
    tl.store(
        scales_b + scale_slot,
        (delta_exponent + 127).to(tl.uint8),
    )
    tl.store(
        scales_b + scale_slot + 4,
        (previous_exponent + 127).to(tl.uint8),
    )


def decode_e2(packed: torch.Tensor) -> torch.Tensor:
    levels = torch.tensor(
        (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0),
        device=packed.device,
    )
    codes = torch.stack((packed & 15, packed >> 4), dim=-1)
    signs = torch.where(
        (codes & 8) != 0,
        torch.tensor(-1.0, device=packed.device),
        torch.tensor(1.0, device=packed.device),
    )
    return signs * levels[(codes & 7).long()]


def time_graph(graph, warmup: int, samples: int):
    for _ in range(warmup):
        graph.replay()
    torch.cuda.synchronize()
    values = []
    for _ in range(samples):
        begin = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        begin.record()
        graph.replay()
        end.record()
        end.synchronize()
        values.append(begin.elapsed_time(end) * 1000.0)
    return {
        "mean": statistics.mean(values),
        "median": statistics.median(values),
        "minimum": min(values),
        "stdev": statistics.pstdev(values),
    }


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch", type=int, choices=(1, 2), default=1)
    parser.add_argument("--cond", type=int, default=2)
    parser.add_argument("--seed", type=int, default=48096)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--samples", type=int, default=80)
    args = parser.parse_args()

    data = generate_input(
        args.batch, N, args.cond, args.seed, case="dense"
    )
    previous, current = differential.prefix_pair(data)
    previous = previous.to(torch.float16)
    current = current.to(torch.float16)
    packed_shape = (args.batch, TAIL_BLOCKS * BLOCK, N)
    scale_shape = (args.batch, TAIL_BLOCKS, N // BLOCK, 8)
    packed_a = torch.empty(
        packed_shape, dtype=torch.uint8, device=data.device
    )
    packed_b = torch.empty_like(packed_a)
    scales_a = torch.empty(
        scale_shape, dtype=torch.uint8, device=data.device
    )
    scales_b = torch.empty_like(scales_a)
    tasks = args.batch * TAIL_BLOCKS * K_GROUPS

    def launch():
        return _pack_n4096_differential_fp4_root[(tasks,)](
            previous,
            current,
            packed_a,
            packed_b,
            scales_a,
            scales_b,
            n=N,
            TAIL_BLOCKS=TAIL_BLOCKS,
            K_GROUPS=K_GROUPS,
            CUTOFF=CUTOFF,
            num_warps=8,
            num_stages=1,
        )

    compiled = launch()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        launch()
    torch.cuda.synchronize()

    # Check one tile from each end of the packed domain against direct
    # decoding.  The packed byte layout is also the future MMA layout.
    checks = []
    for tail_row_block, k_block in (
        (0, 0),
        (TAIL_BLOCKS - 1, N // BLOCK - 1),
    ):
        row0 = (tail_row_block + CUTOFF) * BLOCK
        k0 = k_block * BLOCK
        old = previous[0, row0 : row0 + BLOCK, k0 : k0 + BLOCK].float()
        new = current[0, row0 : row0 + BLOCK, k0 : k0 + BLOCK].float()
        delta = new - old
        a_tile = packed_a[
            0,
            tail_row_block * BLOCK : (tail_row_block + 1) * BLOCK,
            k_block * BLOCK : (k_block + 1) * BLOCK,
        ]
        b_tile = packed_b[
            0,
            tail_row_block * BLOCK : (tail_row_block + 1) * BLOCK,
            k_block * BLOCK : (k_block + 1) * BLOCK,
        ]
        a_values = decode_e2(a_tile)
        b_values = decode_e2(b_tile)
        a_scales = torch.exp2(
            scales_a[0, tail_row_block, k_block].float() - 127.0
        )
        b_scales = torch.exp2(
            scales_b[0, tail_row_block, k_block].float() - 127.0
        )
        a_decoded = torch.cat(
            (
                a_values[:, :64].reshape(BLOCK, 4, 16, 2)
                * a_scales[:4, None, None],
                a_values[:, 64:].reshape(BLOCK, 4, 16, 2)
                * a_scales[4:, None, None],
            ),
            dim=1,
        ).reshape(BLOCK, 256)
        b_decoded = torch.cat(
            (
                b_values[:, :64].reshape(BLOCK, 4, 16, 2)
                * b_scales[:4, None, None],
                b_values[:, 64:].reshape(BLOCK, 4, 16, 2)
                * b_scales[4:, None, None],
            ),
            dim=1,
        ).reshape(BLOCK, 256)
        expected_a = torch.cat((new, delta), dim=1)
        expected_b = torch.cat((delta, old), dim=1)
        checks.append(
            {
                "row_block": tail_row_block + CUTOFF,
                "k_block": k_block,
                "a_max_abs": float(
                    (a_decoded - expected_a).abs().amax()
                ),
                "b_max_abs": float(
                    (b_decoded - expected_b).abs().amax()
                ),
                "a_finite": bool(torch.isfinite(a_decoded).all()),
                "b_finite": bool(torch.isfinite(b_decoded).all()),
            }
        )

    timing = time_graph(graph, args.warmup, args.samples)
    print(
        "RESULT",
        {
            "batch": args.batch,
            "checks": checks,
            "packed_bytes": packed_a.numel() + packed_b.numel(),
            "scale_bytes": scales_a.numel() + scales_b.numel(),
            "timing_us": timing,
            "resources": {
                "shared": int(compiled.metadata.shared),
                "regs": int(compiled.n_regs),
                "spills": int(compiled.n_spills),
                "warps": int(compiled.metadata.num_warps),
            },
        },
        flush=True,
    )


if __name__ == "__main__":
    main()
