"""E1627: 2-D Triton gather reusing each order vector across row tiles."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import statistics

import torch
import triton
import triton.language as tl

import submission as sub
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "1aef26cd4c7074b826dc190d4181ce929b6ec10f9e37edad1b9ad80f28957db1"
OUTPUT = ROOT / "results/e1627_tiled_square_gather.json"


@triton.jit
def tiled_gather(source, order, output, N: tl.constexpr,
                 BLOCK_ROWS: tl.constexpr, BLOCK_COLS: tl.constexpr):
    batch = tl.program_id(0)
    rows = tl.program_id(1) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
    columns = tl.arange(0, BLOCK_COLS)
    column_mask = columns < N
    source_columns = tl.load(
        order + batch * N + columns, mask=column_mask, other=0
    )
    mask = (rows[:, None] < N) & column_mask[None, :]
    base = batch * N * N
    values = tl.load(
        source + base + rows[:, None] * N + source_columns[None, :],
        mask=mask, other=0.0,
    )
    tl.store(
        output + base + rows[:, None] * N + columns[None, :], values, mask=mask
    )


@torch.no_grad()
def candidate(source, order, block_rows, warps):
    batch, n, _ = source.shape
    output = torch.empty_like(source)
    block_cols = triton.next_power_of_2(n)
    tiled_gather[(batch, triton.cdiv(n, block_rows))](
        source, order, output, N=n, BLOCK_ROWS=block_rows, BLOCK_COLS=block_cols,
        num_warps=warps, num_stages=1,
    )
    return output


def elapsed(function):
    clear_l2_cache(); begin, end = torch.cuda.Event(True), torch.cuda.Event(True)
    begin.record(); output = function(); end.record(); end.synchronize()
    value = float(begin.elapsed_time(end)); del output; return value


def compare(source, order, block_rows, warps, pairs=50):
    batch, n, _ = source.shape
    functions = {"flat": lambda: sub._e160_gather_columns(source, order),
                 "tiled": lambda: candidate(source, order, block_rows, warps)}
    outputs = {name: function() for name, function in functions.items()}
    bitwise = bool(torch.equal(outputs["flat"], outputs["tiled"])); del outputs
    torch.cuda.synchronize(); samples = {name: [] for name in functions}; savings = []
    for index in range(pairs):
        sequence = tuple(functions) if index % 2 == 0 else tuple(reversed(functions)); row = {}
        for name in sequence:
            row[name] = elapsed(functions[name]); samples[name].append(row[name])
        savings.append(row["flat"] - row["tiled"])
    return {"batch": batch, "n": n, "block_rows": block_rows, "warps": warps,
            "bitwise": bitwise,
            "medians_ms": {name: statistics.median(values) for name, values in samples.items()},
            "paired_saving_median_ms": statistics.median(savings),
            "wins": sum(value > 0 for value in savings), "pairs": pairs}


@torch.no_grad()
def main():
    digest = hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()
    if digest != EXPECTED: raise RuntimeError(digest)
    rows = []; generator = torch.Generator(device="cuda").manual_seed(1627)
    geometries = ((640, 384), (60, 768), (32, 512), (16, 1024), (8, 2048))
    for batch, n in geometries:
        source = torch.randn((batch, n, n), device="cuda", generator=generator)
        order = torch.argsort(torch.randn((batch, n), device="cuda", generator=generator), dim=1)
        candidates = (1, 2, 4, 8, 16) if n <= 512 else ((1, 2, 4, 8) if n <= 1024 else (1, 2, 4))
        for block_rows in candidates:
            for warps in (4, 8):
                try:
                    row = compare(source, order, block_rows, warps)
                except Exception as error:
                    row = {"batch": batch, "n": n, "block_rows": block_rows,
                           "warps": warps, "error": f"{type(error).__name__}: {error}"}
                    torch.cuda.synchronize()
                rows.append(row); print(row, flush=True)
        del source, order
    result = {"experiment": "E1627 tiled square gather", "submission_sha256": digest,
              "rows": rows, "submission_modified": False}
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n"); print(OUTPUT, flush=True)


if __name__ == "__main__": main()
