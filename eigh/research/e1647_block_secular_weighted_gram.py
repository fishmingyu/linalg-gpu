"""E1647: weighted-Gram floor for one rank-32 block-secular evaluation."""

from __future__ import annotations

import json
from pathlib import Path
import statistics
import sys

import torch
import triton
import triton.language as tl


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from utils import clear_l2_cache


@triton.jit
def _weighted_secular_gram_kernel(
    diagonal,
    update,
    shifts,
    output,
    n: tl.constexpr,
    rank: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_R: tl.constexpr,
):
    tile = tl.program_id(0)
    root = tl.program_id(1)
    matrix = tl.program_id(2)
    tiles = tl.cdiv(rank, BLOCK_R)
    tile_row = tile // tiles
    tile_col = tile - tile_row * tiles
    rows = tile_row * BLOCK_R + tl.arange(0, BLOCK_R)
    cols = tile_col * BLOCK_R + tl.arange(0, BLOCK_R)
    shift = tl.load(shifts + matrix * n + root)
    accumulator = tl.zeros((BLOCK_R, BLOCK_R), dtype=tl.float32)
    for begin in range(0, n, BLOCK_N):
        items = begin + tl.arange(0, BLOCK_N)
        item_mask = items < n
        pole = tl.load(
            diagonal + matrix * n + items, mask=item_mask, other=0.0
        )
        inverse = tl.where(item_mask, 1.0 / (pole - shift), 0.0)
        left = tl.load(
            update
            + matrix * n * rank
            + items[:, None] * rank
            + rows[None, :],
            mask=item_mask[:, None] & (rows[None, :] < rank),
            other=0.0,
        )
        right = tl.load(
            update
            + matrix * n * rank
            + items[:, None] * rank
            + cols[None, :],
            mask=item_mask[:, None] & (cols[None, :] < rank),
            other=0.0,
        )
        accumulator += tl.dot(
            tl.trans(left), right * inverse[:, None], input_precision="tf32"
        )
    accumulator += (rows[:, None] == cols[None, :]).to(tl.float32)
    destination = (
        matrix * n * rank * rank
        + root * rank * rank
        + rows[:, None] * rank
        + cols[None, :]
    )
    tl.store(
        output + destination,
        accumulator,
        mask=(rows[:, None] < rank) & (cols[None, :] < rank),
    )


def weighted_gram(diagonal, update, shifts, block_n, block_r=16, num_warps=4):
    batch, n = diagonal.shape
    rank = update.shape[-1]
    output = torch.empty(
        (batch, n, rank, rank), device=diagonal.device, dtype=torch.float32
    )
    tiles = triton.cdiv(rank, block_r)
    _weighted_secular_gram_kernel[(tiles * tiles, n, batch)](
        diagonal,
        update,
        shifts,
        output,
        n=n,
        rank=rank,
        BLOCK_N=block_n,
        BLOCK_R=block_r,
        num_warps=num_warps,
    )
    return output


def timed(function, repeats=9):
    function()
    torch.cuda.synchronize()
    samples = []
    for _ in range(repeats):
        clear_l2_cache()
        begin = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        begin.record()
        output = function()
        end.record()
        end.synchronize()
        samples.append(float(begin.elapsed_time(end)))
        del output
    return {
        "median_ms": statistics.median(samples),
        "minimum_ms": min(samples),
        "samples_ms": samples,
    }


@torch.no_grad()
def main():
    batch, n, rank = 31, 1024, 32
    torch.manual_seed(1647)
    diagonal = torch.randn((batch, n), device="cuda").sort(1).values
    update = 0.03 * torch.randn((batch, n, rank), device="cuda")
    fraction = (torch.arange(n, device="cuda") + 0.37) / n
    shifts = diagonal[:, :1] + fraction[None] * (
        diagonal[:, -1:] - diagonal[:, :1]
    )

    configurations = {}
    for block_n, block_r, warps in (
        (32, 16, 4),
        (64, 16, 4),
        (128, 16, 4),
        (32, 16, 8),
        (64, 16, 8),
        (32, 32, 8),
    ):
        name = f"n{block_n}_r{block_r}_w{warps}"
        try:
            configurations[name] = timed(
                lambda bn=block_n, br=block_r, w=warps: weighted_gram(
                    diagonal, update, shifts, bn, br, w
                )
            )
        except Exception as error:
            configurations[name] = {"error": repr(error)}

    winner_name, winner = min(
        (
            (name, row)
            for name, row in configurations.items()
            if "median_ms" in row
        ),
        key=lambda item: item[1]["median_ms"],
    )
    reference = torch.eye(rank, device="cuda")[None, None] + torch.einsum(
        "bnr,bns,bnk->bkrs",
        update[:1].double(),
        update[:1].double(),
        1.0 / (diagonal[:1, :, None].double() - shifts[:1, None, :8].double()),
    )
    candidate = weighted_gram(
        diagonal[:1], update[:1], shifts[:1], 32, 16, 4
    )[:, :8]
    report = {
        "experiment": "E1647 rank-32 block-secular weighted-Gram floor",
        "shape": {"batch": batch, "n": n, "rank": rank},
        "configurations": configurations,
        "winner": {"name": winner_name, **winner},
        "one_evaluation_budget_for_20_steps_ms": 8.0 / 20.0,
        "reference_max_abs_error_first8": float(
            (candidate.double() - reference).abs().amax()
        ),
        "excludes": [
            "32x32 inertia/eigendecomposition",
            "root bracketing and updates",
            "direct eigenvector synthesis",
            "orthogonality repair",
        ],
    }
    path = ROOT / "results/e1647_block_secular_weighted_gram.json"
    path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
