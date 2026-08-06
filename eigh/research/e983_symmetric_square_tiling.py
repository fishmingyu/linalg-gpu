"""E983: tile sweep for the E982 batched symmetric n512 square."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import statistics
import sys

import torch
import triton
import triton.language as tl


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from reference import generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.e982_lapack_root_symmetric_square import (
    EXPECTED_HASH,
    symmetric_square512 as b128_square,
)
from utils import clear_l2_cache


OUTPUT = ROOT / "results/e983_symmetric_square_tiling_bad6f6e3.json"


@triton.jit
def _symmetric_square512_b64_kernel(matrix, output, n: tl.constexpr):
    batch = tl.program_id(0)
    tile = tl.program_id(1)
    # Packed upper triangle of an 8x8 tile matrix.  Row starts are
    # 0, 8, 15, 21, 26, 30, 33, 35.
    tile_row = tl.where(
        tile < 8,
        0,
        tl.where(
            tile < 15,
            1,
            tl.where(
                tile < 21,
                2,
                tl.where(
                    tile < 26,
                    3,
                    tl.where(
                        tile < 30,
                        4,
                        tl.where(tile < 33, 5, tl.where(tile < 35, 6, 7)),
                    ),
                ),
            ),
        ),
    )
    start = tl.where(
        tile_row == 0,
        0,
        tl.where(
            tile_row == 1,
            8,
            tl.where(
                tile_row == 2,
                15,
                tl.where(
                    tile_row == 3,
                    21,
                    tl.where(
                        tile_row == 4,
                        26,
                        tl.where(tile_row == 5, 30, tl.where(tile_row == 6, 33, 35)),
                    ),
                ),
            ),
        ),
    )
    tile_col = tile_row + tile - start
    rows = tile_row * 64 + tl.arange(0, 64)
    cols = tile_col * 64 + tl.arange(0, 64)
    base = batch * n * n
    accumulator = tl.zeros((64, 64), dtype=tl.float32)
    for inner_start in range(0, n, 32):
        inner = inner_start + tl.arange(0, 32)
        left = tl.load(
            matrix + base + rows[:, None] * n + inner[None, :]
        )
        right = tl.load(
            matrix + base + inner[:, None] * n + cols[None, :]
        )
        accumulator = tl.dot(
            left, right, accumulator, input_precision="tf32"
        )
    tl.store(
        output + base + rows[:, None] * n + cols[None, :], accumulator
    )
    tl.store(
        output + base + cols[:, None] * n + rows[None, :],
        tl.trans(accumulator),
        mask=tile_row != tile_col,
    )


@torch.no_grad()
def b64_square(matrix: torch.Tensor, warps: int) -> torch.Tensor:
    output = torch.empty_like(matrix)
    _symmetric_square512_b64_kernel[(matrix.shape[0], 36)](
        matrix,
        output,
        n=512,
        num_warps=warps,
        num_stages=3,
    )
    return output


def elapsed(function) -> float:
    clear_l2_cache()
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    begin.record()
    value = function()
    end.record()
    end.synchronize()
    milliseconds = float(begin.elapsed_time(end))
    del value
    return milliseconds


@torch.no_grad()
def main():
    digest = hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()
    if digest != EXPECTED_HASH:
        raise RuntimeError(f"source drift: {digest}")
    matrix = generate_input(
        640,
        512,
        0,
        benchmark_input_seed(780001),
        "lapack_dense_even_spectrum",
    ) / 1.2
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("high")
    try:
        functions = {
            "torch_bmm": lambda: matrix @ matrix,
            "b128_w8": lambda: b128_square(matrix),
            "b64_w4": lambda: b64_square(matrix, 4),
            "b64_w8": lambda: b64_square(matrix, 8),
        }
        for function in functions.values():
            function()
        torch.cuda.synchronize()
        samples = {name: [] for name in functions}
        names = tuple(functions)
        for repeat in range(32):
            order = names if repeat % 2 == 0 else tuple(reversed(names))
            for name in order:
                samples[name].append(elapsed(functions[name]))
        reference = functions["torch_bmm"]()
        errors = {}
        for name in names[1:]:
            value = functions[name]()
            errors[name] = {
                "max_abs": float((value - reference).abs().amax()),
                "relative_l1": float(
                    (value - reference).abs().sum()
                    / reference.abs().sum().clamp_min(1.0e-30)
                ),
                "symmetry_max_abs": float((value - value.mT).abs().amax()),
            }
        result = {
            "experiment": "E983 symmetric-square tiling",
            "submission_sha256": digest,
            "timing": {
                name: {
                    "median_ms": statistics.median(values),
                    "samples_ms": values,
                }
                for name, values in samples.items()
            },
            "errors": errors,
        }
    finally:
        torch.set_float32_matmul_precision(previous)
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
