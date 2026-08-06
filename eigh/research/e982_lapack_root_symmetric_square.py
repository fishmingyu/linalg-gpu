"""E982: exploit symmetry in the two LAPACK root projector squarings.

The production root forms P^2 and P^4 with generic batched GEMMs even though
P is symmetric.  This prototype computes only the ten upper 128x128 tiles of
each 512x512 square and mirrors off-diagonal tiles on store.  It keeps the
polynomial, range schedule, QR checkpoints, and parent repair unchanged.
"""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import inspect
import json
from pathlib import Path
import statistics
import sys

import torch
import triton
import triton.language as tl


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import submission as sub
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


EXPECTED_HASH = "bad6f6e3da4ff4d71bbcea4aaf3063f695f78b45429f917bfb1194ecec34e1d4"
OUTPUT = ROOT / "results/e982_lapack_root_symmetric_square_bad6f6e3.json"
ORIGINAL_ROOT = sub.reuse_zero_root_split


@triton.jit
def _symmetric_square512_b128_kernel(matrix, output, n: tl.constexpr):
    batch = tl.program_id(0)
    tile = tl.program_id(1)

    # Packed upper triangle for a 4x4 tile matrix:
    # (0,0..3), (1,1..3), (2,2..3), (3,3).
    tile_row = tl.where(
        tile < 4,
        0,
        tl.where(tile < 7, 1, tl.where(tile < 9, 2, 3)),
    )
    tile_col = tl.where(
        tile < 4,
        tile,
        tl.where(tile < 7, tile - 3, tl.where(tile < 9, tile - 5, 3)),
    )
    rows = tile_row * 128 + tl.arange(0, 128)
    cols = tile_col * 128 + tl.arange(0, 128)
    base = batch * n * n
    accumulator = tl.zeros((128, 128), dtype=tl.float32)
    for start in range(0, n, 32):
        inner = start + tl.arange(0, 32)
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
def symmetric_square512(matrix: torch.Tensor) -> torch.Tensor:
    if matrix.ndim != 3 or matrix.shape[-2:] != (512, 512):
        raise ValueError("E982 symmetric square expects batched n512")
    output = torch.empty_like(matrix)
    _symmetric_square512_b128_kernel[(matrix.shape[0], 10)](
        matrix,
        output,
        n=512,
        num_warps=8,
        num_stages=3,
    )
    return output


def build_candidate_root():
    source = inspect.getsource(ORIGINAL_ROOT)
    source = source.replace(
        "def reuse_zero_root_split(", "def e982_reuse_zero_root_split(", 1
    )
    anchor = "low_projector = low_projector @ low_projector"
    if source.count(anchor) != 2:
        raise RuntimeError("root square anchors changed")
    source = source.replace(
        anchor, "low_projector = symmetric_square512(low_projector)"
    )
    namespace = dict(sub.__dict__)
    namespace["symmetric_square512"] = symmetric_square512
    exec(compile(source, "<e982_root>", "exec"), namespace)
    return namespace["e982_reuse_zero_root_split"]


CANDIDATE_ROOT = build_candidate_root()


@contextmanager
def patched(candidate: bool):
    sub.reuse_zero_root_split = CANDIDATE_ROOT if candidate else ORIGINAL_ROOT
    try:
        yield
    finally:
        sub.reuse_zero_root_split = ORIGINAL_ROOT


def matrix(rotation: int | None = None) -> torch.Tensor:
    declared = 780001 if rotation is None else _combine(780001, rotation)
    return generate_input(
        640,
        512,
        0,
        benchmark_input_seed(declared),
        "lapack_dense_even_spectrum",
    )


@torch.no_grad()
def parent(data: torch.Tensor, candidate: bool):
    with patched(candidate):
        return sub.custom_kernel(data)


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

    data = matrix()
    parent(data, False)
    parent(data, True)
    torch.cuda.synchronize()

    samples = {"production": [], "candidate": []}
    savings = []
    for repeat in range(32):
        order = (False, True) if repeat % 2 == 0 else (True, False)
        row = {}
        for candidate in order:
            label = "candidate" if candidate else "production"
            row[label] = elapsed(lambda c=candidate: parent(data, c))
            samples[label].append(row[label])
        savings.append(row["production"] - row["candidate"])
        print(
            f"pair={repeat + 1:02d}/32 production={row['production']:.6f} "
            f"candidate={row['candidate']:.6f} save={savings[-1]:+.6f}",
            flush=True,
        )

    audits = []
    for rotation in (None, 17, 5907, 99173, 20260703, 271828, 314159):
        value = matrix(rotation)
        output = parent(value, True)
        checker = check_implementation(value, output)
        audits.append(
            {
                "rotation": rotation,
                "checker": list(checker),
                "finite": bool(
                    torch.isfinite(output[0]).all()
                    and torch.isfinite(output[1]).all()
                ),
            }
        )
        print(f"rotation={rotation} checker={checker}", flush=True)

    result = {
        "experiment": "E982 LAPACK root symmetric-square",
        "submission_sha256": digest,
        "timing": {
            "pairs": len(savings),
            "production_median_ms": statistics.median(samples["production"]),
            "candidate_median_ms": statistics.median(samples["candidate"]),
            "paired_saving_median_ms": statistics.median(savings),
            "wins": sum(value > 0 for value in savings),
            "production_samples_ms": samples["production"],
            "candidate_samples_ms": samples["candidate"],
            "paired_savings_ms": savings,
        },
        "audits": audits,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result["timing"], indent=2), flush=True)


if __name__ == "__main__":
    main()
