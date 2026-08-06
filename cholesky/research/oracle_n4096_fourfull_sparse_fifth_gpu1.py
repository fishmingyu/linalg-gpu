"""Exact math oracle for replacing the fifth n=4096 wave by a sparse wave.

This is deliberately research-only.  It reproduces the packed-FP16 state
recurrence used by the current n=4096 route, then evaluates structured masks
for the fifth wave followed by the current sparse terminal bridge.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass

import torch

from reference import generate_input


N = 4096
BLOCK = 128
BLOCKS = N // BLOCK
BASE_SEEDS = {1: 48096, 2: 514096}

WAVE_BASE = (
    0.9642525911331177,
    0.935393750667572,
    0.7697351574897766,
    0.8718098402023315,
    0.8970257043838501,
)
WAVE_SLOPE = (
    -1.0,
    -0.36283865571022034,
    0.4463522434234619,
    0.08861520141363144,
    0.01049625501036644,
)
WAVE_CURVE = (
    0.48093143105506897,
    0.4801524877548218,
    0.26031267642974854,
    -0.5310379266738892,
    -0.7444061040878296,
)
WAVE_CUBIC = (
    -0.39388638734817505,
    -0.23576711118221283,
    0.006051782518625259,
    0.7318341732025146,
    -0.3823258578777313,
)
DIAGONAL_BASE = (
    -0.19887028634548187,
    -0.0183014664798975,
    -0.15817323327064514,
    -0.08789250999689102,
    -0.02444486878812313,
)
DIAGONAL_SLOPE = (
    0.4270329475402832,
    0.800000011920929,
    0.7203459739685059,
    0.4060589373111725,
    0.11838330328464508,
)
DIAGONAL_CURVE = (
    -0.23485064506530762,
    0.19224725663661957,
    0.6812770962715149,
    0.7777166962623596,
    0.3092901408672333,
)
DIAGONAL_CUBIC = (
    0.5874711871147156,
    0.33612462878227234,
    -0.2732192575931549,
    0.259537011384964,
    0.3706797659397125,
)

BRIDGE_START = 17
BRIDGE_EXTRA_ROWS = (16, 21, 26, 31)
BRIDGE_BASE = 0.8756452798843384
BRIDGE_SLOPE = -0.10085078328847885
BRIDGE_CURVE = -0.10680907964706421
BRIDGE_CUBIC = -0.06300850957632065
BRIDGE_DIAGONAL_BASE = -0.004988174419850111
BRIDGE_DIAGONAL_SLOPE = 0.0466826930642128
BRIDGE_DIAGONAL_CURVE = 0.2366684079170227
BRIDGE_DIAGONAL_CUBIC = 0.4470316469669342


@dataclass(frozen=True)
class Mask:
    name: str
    tiles: tuple[tuple[int, int], ...]


def coordinates(device):
    x = (
        torch.arange(N, device=device, dtype=torch.float32) + 0.5
    ) / N
    centered = x - 0.5
    quadratic = centered.square() - (1.0 / 12.0)
    cubic = centered * quadratic
    return x, quadratic, cubic


def initialize(data: torch.Tensor):
    axis = torch.arange(N, device=data.device)
    diagonal = data.diagonal(dim1=-2, dim2=-1).sqrt()
    result = torch.where(
        axis[:, None] > axis[None, :],
        data / diagonal[:, None, :],
        0.0,
    )
    result.diagonal(dim1=-2, dim2=-1).copy_(diagonal)
    return result


def product_residual(data: torch.Tensor, current: torch.Tensor):
    product = torch.bmm(
        current.to(torch.float16),
        current.to(torch.float16).mT,
        out_dtype=torch.float32,
    )
    return data - product


def wave(data: torch.Tensor, current: torch.Tensor, iteration: int):
    x, quadratic, cubic = coordinates(data.device)
    residual = product_residual(data, current)
    diagonal = current.diagonal(dim1=-2, dim2=-1)
    gain = (
        WAVE_BASE[iteration]
        + WAVE_SLOPE[iteration] * x
        + WAVE_CURVE[iteration] * quadratic
        + WAVE_CUBIC[iteration] * cubic
    )
    diagonal_gain = torch.clamp(
        DIAGONAL_BASE[iteration]
        + DIAGONAL_SLOPE[iteration] * x
        + DIAGONAL_CURVE[iteration] * quadratic
        + DIAGONAL_CUBIC[iteration] * cubic,
        -1.0,
        1.4,
    )
    updated = current + gain[None, None, :] * residual / diagonal[
        :, None, :
    ]
    updated.tril_()
    updated.diagonal(dim1=-2, dim2=-1).copy_(
        torch.sqrt(
            torch.clamp_min(
                diagonal.square()
                + diagonal_gain[None, :]
                * residual.diagonal(dim1=-2, dim2=-1),
                torch.finfo(torch.float32).tiny,
            )
        )
    )
    return updated


def tile_mask(tiles: tuple[tuple[int, int], ...], device):
    block_rows = torch.arange(N, device=device) // BLOCK
    result = torch.zeros((BLOCKS, BLOCKS), dtype=torch.bool, device=device)
    for row, column in tiles:
        result[row, column] = True
    return result[block_rows[:, None], block_rows[None, :]].tril()


def select_tiles(
    four: torch.Tensor,
    five: torch.Tensor,
    tiles: tuple[tuple[int, int], ...],
):
    mask = tile_mask(tiles, four.device)
    return torch.where(mask[None, :, :], five, four)


def bridge(
    data: torch.Tensor,
    packed_current: torch.Tensor,
    *,
    base_output: torch.Tensor | None = None,
    start: int = BRIDGE_START,
    extras: tuple[tuple[int, int], ...] = tuple(
        (row, 16) for row in BRIDGE_EXTRA_ROWS
    ),
    scale: float = 1.0,
):
    x, quadratic, cubic = coordinates(data.device)
    if base_output is None:
        base_output = packed_current
    residual = product_residual(data, packed_current)
    diagonal = packed_current.diagonal(dim1=-2, dim2=-1)
    gain = scale * (
        BRIDGE_BASE
        + BRIDGE_SLOPE * x
        + BRIDGE_CURVE * quadratic
        + BRIDGE_CUBIC * cubic
    )
    diagonal_gain = torch.clamp(
        scale
        * (
            BRIDGE_DIAGONAL_BASE
            + BRIDGE_DIAGONAL_SLOPE * x
            + BRIDGE_DIAGONAL_CURVE * quadratic
            + BRIDGE_DIAGONAL_CUBIC * cubic
        ),
        -0.2,
        0.5,
    )
    updated = packed_current + gain[None, None, :] * residual / diagonal[
        :, None, :
    ]
    updated.tril_()
    updated.diagonal(dim1=-2, dim2=-1).copy_(
        torch.sqrt(
            torch.clamp_min(
                diagonal.square()
                + diagonal_gain[None, :]
                * residual.diagonal(dim1=-2, dim2=-1),
                torch.finfo(torch.float32).tiny,
            )
        )
    )
    local_tiles = tuple(
        (row, column)
        for row in range(start, BLOCKS)
        for column in range(start, row + 1)
    )
    return select_tiles(base_output, updated, local_tiles + extras)


def scores(data: torch.Tensor, current: torch.Tensor):
    residual = (torch.bmm(current, current.mT) - data).abs().sum(dim=-2)
    scale = data.abs().sum(dim=-2).amax(dim=-1)
    normalized = residual / (
        torch.finfo(torch.float32).eps * N * scale[:, None]
    )
    return normalized.amax(dim=-1), normalized


def work(tiles):
    # Each column block consumes 2*(column+1) K64 operand tiles.
    return sum(2 * (column + 1) for _, column in tiles)


def masks():
    all_tiles = tuple(
        (row, column)
        for row in range(BLOCKS)
        for column in range(row + 1)
    )
    result = [Mask("none", ()), Mask("full", all_tiles)]
    for cutoff in range(4, 29, 2):
        result.append(
            Mask(
                f"prefix_c{cutoff}",
                tuple(tile for tile in all_tiles if tile[1] < cutoff),
            )
        )
        result.append(
            Mask(
                f"tail_c{cutoff}",
                tuple(tile for tile in all_tiles if tile[1] >= cutoff),
            )
        )
        result.append(
            Mask(
                f"rows_r{cutoff}",
                tuple(tile for tile in all_tiles if tile[0] >= cutoff),
            )
        )
    all_tiles_set = set(all_tiles)
    for cutoff in (5, 7, 9):
        result.append(
            Mask(
                f"tail_c{cutoff}",
                tuple(tile for tile in all_tiles if tile[1] >= cutoff),
            )
        )
    for extra_count in (2, 4, 6, 8, 12, 16, 20, 24):
        column = 8
        span = BLOCKS - column
        rows = tuple(
            column
            + (
                index * (span - 1) + max(extra_count - 2, 0) // 2
            )
            // max(extra_count - 1, 1)
            for index in range(extra_count)
        )
        selected = {
            tile for tile in all_tiles_set if tile[1] >= column + 1
        }
        selected.update((row, column) for row in rows)
        result.append(
            Mask(
                f"tail_c9_extra{extra_count}",
                tuple(sorted(selected)),
            )
        )
    return result


def report(name, data, factor, tile_count=0, tile_work=0):
    maximum, normalized = scores(data, factor)
    per_matrix = [float(value) for value in maximum]
    block_max = [
        float(
            normalized[
                :, block * BLOCK : (block + 1) * BLOCK
            ].max()
        )
        for block in range(BLOCKS)
    ]
    print(
        "RESULT",
        name,
        "tiles",
        tile_count,
        "work",
        tile_work,
        "max",
        max(per_matrix),
        "per_matrix",
        per_matrix,
        "block_max",
        block_max,
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode",
        choices=("basics", "masks", "greedy", "sweep"),
        default="basics",
    )
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--seed-start", type=int, default=610000)
    parser.add_argument("--count", type=int, default=64)
    args = parser.parse_args()
    old_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        with torch.inference_mode():
            if args.mode == "sweep":
                candidates = {
                    "full": tuple(
                        (row, column)
                        for row in range(BLOCKS)
                        for column in range(row + 1)
                    ),
                    "tail6": tuple(
                        (row, column)
                        for row in range(BLOCKS)
                        for column in range(row + 1)
                        if column >= 6
                    ),
                    "tail7": tuple(
                        (row, column)
                        for row in range(BLOCKS)
                        for column in range(row + 1)
                        if column >= 7
                    ),
                    "tail8": tuple(
                        (row, column)
                        for row in range(BLOCKS)
                        for column in range(row + 1)
                        if column >= 8
                    ),
                    "tail9_greedy5": tuple(
                        (row, column)
                        for row in range(BLOCKS)
                        for column in range(row + 1)
                        if column >= 9
                    )
                    + tuple((row, 8) for row in (29, 10, 31, 15, 22)),
                    "tail9_uniform8": tuple(
                        (row, column)
                        for row in range(BLOCKS)
                        for column in range(row + 1)
                        if column >= 9
                    )
                    + (
                        (8, 8),
                        (11, 8),
                        (15, 8),
                        (18, 8),
                        (21, 8),
                        (24, 8),
                        (28, 8),
                        (31, 8),
                    ),
                }
                tail10 = tuple(
                    (row, column)
                    for row in range(BLOCKS)
                    for column in range(row + 1)
                    if column >= 10
                )
                uniform = lambda column, count: tuple(
                    (
                        column
                        + (
                            index * (BLOCKS - column - 1)
                            + max(count - 2, 0) // 2
                        )
                        // max(count - 1, 1),
                        column,
                    )
                    for index in range(count)
                )
                candidates["tail10_12_8"] = (
                    tail10 + uniform(9, 12) + uniform(8, 8)
                )
                candidates["tail10_10_8"] = (
                    tail10 + uniform(9, 10) + uniform(8, 8)
                )
                history_candidates = {
                    name: tiles for name, tiles in candidates.items()
                }
                history_candidates["tail10_12_8"] = tail10
                history_candidates["tail10_10_8"] = tail10
                worst = {name: 0.0 for name in candidates}
                failures = {name: 0 for name in candidates}
                worst_seed = {name: -1 for name in candidates}
                for seed in range(
                    args.seed_start, args.seed_start + args.count
                ):
                    data = generate_input(args.batch, N, 2, seed)
                    current = initialize(data).to(torch.float16).float()
                    for iteration in range(4):
                        current = wave(data, current, iteration).to(
                            torch.float16
                        ).float()
                    four = current
                    five = wave(data, four, 4)
                    five_packed = five.to(torch.float16).float()
                    per_seed = {}
                    for name, tiles in candidates.items():
                        hybrid_packed = select_tiles(
                            four,
                            five_packed,
                            history_candidates[name],
                        )
                        hybrid_output = select_tiles(four, five, tiles)
                        output = bridge(
                            data,
                            hybrid_packed,
                            base_output=hybrid_output,
                        )
                        maximum, _ = scores(data, output)
                        value = float(maximum.max())
                        per_seed[name] = value
                        failures[name] += int(value > 20.0)
                        if value > worst[name]:
                            worst[name] = value
                            worst_seed[name] = seed
                    print("SEED", seed, per_seed, flush=True)
                for name in candidates:
                    print(
                        "SUMMARY",
                        name,
                        "tiles",
                        len(candidates[name]),
                        "work",
                        work(candidates[name]),
                        "failures",
                        failures[name],
                        "worst",
                        worst[name],
                        "worst_seed",
                        worst_seed[name],
                        flush=True,
                    )
                return
            data = torch.cat(
                (
                    generate_input(1, N, 2, BASE_SEEDS[1]),
                    generate_input(2, N, 2, BASE_SEEDS[2]),
                ),
                dim=0,
            )
            current = initialize(data).to(torch.float16).float()
            for iteration in range(4):
                current = wave(data, current, iteration).to(
                    torch.float16
                ).float()
            four = current
            five = wave(data, four, 4)
            five_packed = five.to(torch.float16).float()
            report("four", data, four)
            report("four_bridge", data, bridge(data, four))
            report("four_double_bridge", data, bridge(data, bridge(data, four)))
            report("five", data, five, 528, work(
                tuple(
                    (row, column)
                    for row in range(BLOCKS)
                    for column in range(row + 1)
                )
            ))
            report(
                "five_bridge",
                data,
                bridge(data, five_packed, base_output=five),
                528,
            )
            if args.mode == "masks":
                for item in masks():
                    hybrid_packed = select_tiles(
                        four, five_packed, item.tiles
                    )
                    hybrid_output = select_tiles(
                        four, five, item.tiles
                    )
                    output = bridge(
                        data,
                        hybrid_packed,
                        base_output=hybrid_output,
                    )
                    report(
                        item.name,
                        data,
                        output,
                        len(item.tiles),
                        work(item.tiles),
                    )
                    del hybrid_packed, hybrid_output, output
            if args.mode == "greedy":
                tail = tuple(
                    (row, column)
                    for row in range(BLOCKS)
                    for column in range(row + 1)
                    if column >= 9
                )
                selected: list[int] = []
                available = list(range(8, BLOCKS))
                for step in range(12):
                    candidates = []
                    for row in available:
                        tiles = tail + tuple(
                            (selected_row, 8)
                            for selected_row in selected + [row]
                        )
                        hybrid_packed = select_tiles(
                            four, five_packed, tiles
                        )
                        hybrid_output = select_tiles(four, five, tiles)
                        output = bridge(
                            data,
                            hybrid_packed,
                            base_output=hybrid_output,
                        )
                        maximum, _ = scores(data, output)
                        candidates.append(
                            (float(maximum.max()), row, maximum.tolist())
                        )
                    best = min(candidates)
                    _, row, per_matrix = best
                    selected.append(row)
                    available.remove(row)
                    tiles = tail + tuple(
                        (selected_row, 8) for selected_row in selected
                    )
                    print(
                        "GREEDY",
                        step + 1,
                        "row",
                        row,
                        "selected",
                        selected,
                        "tiles",
                        len(tiles),
                        "work",
                        work(tiles),
                        "max",
                        best[0],
                        "per_matrix",
                        per_matrix,
                        flush=True,
                    )
    finally:
        torch.backends.cuda.matmul.allow_tf32 = old_tf32


if __name__ == "__main__":
    main()
