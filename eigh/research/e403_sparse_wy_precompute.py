"""Evaluate the two-multiply n=512 sparse-WY replay.

The production replay evaluates ``V.T @ Q``, ``T.T @ P`` and ``V @ Z`` for
every matrix/column tile.  This experiment moves ``Y = V @ T.T`` into the
factor builder and replays only ``P = V.T @ Q; Q -= Y @ P``.  It keeps the
production Triton matrix x 64-column-tile launch geometry; no persistent CTA
or production source changes are involved.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
from pathlib import Path
import statistics
import time

import torch
import triton
import triton.language as tl

import submission as sub
from reference import check_implementation, generate_input
from research import prototype_exact1024 as proto
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


N = 512
WINDOW = 32
WINDOW_COUNT = 16
MAX_BLOCKS = 16
BLOCK_ROWS = 64
BLOCK_COLS = 64
REPLAY_WARPS = 8


@triton.jit
def _replay_precomputed_y_kernel(
    q,
    reflectors,
    y_factors,
    block_cols: tl.constexpr,
):
    """Two-product replay; FP16 Y is promoted before the TF32x3 dot."""
    batch = tl.program_id(0)
    column_tile = tl.program_id(1)
    local_row = tl.arange(0, 64)
    rank = tl.arange(0, 32)
    columns = column_tile * block_cols + tl.arange(0, block_cols)
    column_mask = columns < 512
    q_base = batch * 512 * 512

    for window_id in tl.range(0, 16):
        high_column = 509 - window_id * 32
        low_column = tl.maximum(0, high_column - 31)
        block_limit = (512 - low_column - 2 + 31) // 32
        for spatial_block in tl.range(0, block_limit):
            column = high_column - rank
            block_count = (512 - column - 2 + 31) // 32
            active = (column >= 0) & (spatial_block < block_count)
            union_start = high_column - 30 + spatial_block * 32
            reflector_lane = local_row[:, None] - (31 - rank[None, :])
            support = column[None, :] + 1 + spatial_block * 32
            reflector_mask = (
                active[None, :]
                & (reflector_lane >= 0)
                & (reflector_lane < 32)
                & (support + reflector_lane < 512)
            )
            vectors = tl.load(
                reflectors
                + batch * 512 * 16 * 64
                + (column[None, :] * 16 + spatial_block) * 64
                + reflector_lane,
                mask=reflector_mask,
                other=0.0,
            )
            y_base = (
                (batch * 16 + window_id) * 16 + spatial_block
            ) * 64 * 32
            y = tl.load(
                y_factors
                + y_base
                + local_row[:, None] * 32
                + rank[None, :]
            ).to(tl.float32)
            rows = union_start + local_row
            row_mask = (rows >= 0) & (rows < 512)
            tile = tl.load(
                q + q_base + rows[:, None] * 512 + columns[None, :],
                mask=row_mask[:, None] & column_mask[None, :],
                other=0.0,
            )
            projection = tl.dot(
                tl.trans(vectors), tile, input_precision="tf32x3"
            )
            tile -= tl.dot(y, projection, input_precision="tf32x3")
            tl.store(
                q + q_base + rows[:, None] * 512 + columns[None, :],
                tile,
                mask=row_mask[:, None] & column_mask[None, :],
            )


def allocate_y(batch: int, *, fp16: bool) -> torch.Tensor:
    return torch.empty(
        (batch, WINDOW_COUNT, MAX_BLOCKS, BLOCK_ROWS, WINDOW),
        device="cuda",
        dtype=torch.float16 if fp16 else torch.float32,
    )


@torch.no_grad()
def build_y(reflectors: torch.Tensor, y: torch.Tensor, *, fp16: bool) -> None:
    proto._build_band32_wy_y_kernel_n512[
        (reflectors.shape[0], WINDOW_COUNT, MAX_BLOCKS)
    ](
        reflectors,
        y,
        window=WINDOW,
        block_rows=BLOCK_ROWS,
        window_count=WINDOW_COUNT,
        store_fp16=fp16,
        num_warps=4,
        num_stages=1,
    )


@torch.no_grad()
def replay_y_prebuilt(
    vectors: torch.Tensor,
    reflectors: torch.Tensor,
    y: torch.Tensor,
) -> torch.Tensor:
    output = vectors.clone()
    _replay_precomputed_y_kernel[
        (vectors.shape[0], triton.cdiv(N, BLOCK_COLS))
    ](
        output,
        reflectors,
        y,
        block_cols=BLOCK_COLS,
        num_warps=REPLAY_WARPS,
        num_stages=1,
    )
    return output


@torch.no_grad()
def replay_two_multiply(
    vectors: torch.Tensor,
    reflectors: torch.Tensor,
    *,
    fp16: bool = False,
) -> torch.Tensor:
    y = allocate_y(vectors.shape[0], fp16=fp16)
    build_y(reflectors, y, fp16=fp16)
    return replay_y_prebuilt(vectors, reflectors, y)


def allocate_factors(batch: int) -> torch.Tensor:
    return torch.empty(
        (batch, 16, 16, 32, 32), device="cuda", dtype=torch.float32
    )


@torch.no_grad()
def build_production_factors(
    reflectors: torch.Tensor, factors: torch.Tensor
) -> None:
    sub._e243_build_band32_sparse_wy_kernel[
        (reflectors.shape[0], 16, 16)
    ](
        reflectors,
        factors,
        num_warps=4,
        num_stages=1,
    )


@torch.no_grad()
def replay_production_prebuilt(
    vectors: torch.Tensor,
    reflectors: torch.Tensor,
    factors: torch.Tensor,
) -> torch.Tensor:
    output = vectors.clone()
    sub._e243_band32_sparse_wy_replay_kernel[(vectors.shape[0], 8)](
        output,
        reflectors,
        factors,
        block_cols=64,
        num_warps=8,
        num_stages=1,
    )
    return output


@contextmanager
def patched_replay(kind: str):
    original = sub._e243_band32_sparse_wy_replay
    if kind == "y_fp32":
        sub._e243_band32_sparse_wy_replay = (
            lambda vectors, reflectors: replay_two_multiply(
                vectors, reflectors, fp16=False
            )
        )
    elif kind == "y_fp16":
        sub._e243_band32_sparse_wy_replay = (
            lambda vectors, reflectors: replay_two_multiply(
                vectors, reflectors, fp16=True
            )
        )
    elif kind != "production":
        raise ValueError(kind)
    try:
        yield
    finally:
        sub._e243_band32_sparse_wy_replay = original


def timed(function, repeats: int, warmup: int = 3) -> dict:
    for _ in range(warmup):
        result = function()
        del result
    torch.cuda.synchronize()
    samples = []
    for _ in range(repeats):
        clear_l2_cache()
        begin = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        begin.record()
        result = function()
        end.record()
        end.synchronize()
        samples.append(begin.elapsed_time(end))
        del result
    return {
        "median_ms": statistics.median(samples),
        "minimum_ms": min(samples),
        "mean_ms": statistics.mean(samples),
        "samples_ms": samples,
    }


@torch.no_grad()
def prepare_mixed_band():
    matrix = generate_input(
        640, 512, 2, benchmark_input_seed(770001), "mixed"
    )
    band = matrix[
        sub.mixed_profile_masks(matrix)["band"]
    ].contiguous()
    tridiagonal, reflectors = sub._e214_band32_to_tridiagonal_n512(band)
    count = band.shape[0]
    vectors = torch.empty_like(band)
    values = torch.empty((count, N), device=band.device)
    workspace = torch.empty_like(band)
    sub._e187_mixed_tridiag24_kernel().launch(
        (count, 1, 1),
        (N, 1, 1),
        (tridiagonal, vectors, values, workspace),
    )
    vectors = sub._band16_repair_twisted512(
        vectors, values, gap=1.0e-4
    )
    return band, vectors, values, reflectors


@torch.no_grad()
def isolated_experiment(repeats: int) -> dict:
    band, vectors, values, reflectors = prepare_mixed_band()
    batch = vectors.shape[0]

    factors = allocate_factors(batch)
    build_production_factors(reflectors, factors)
    y32 = allocate_y(batch, fp16=False)
    build_y(reflectors, y32, fp16=False)
    y16 = allocate_y(batch, fp16=True)
    build_y(reflectors, y16, fp16=True)
    torch.cuda.synchronize()

    production = replay_production_prebuilt(vectors, reflectors, factors)
    candidates = {
        "y_fp32": replay_y_prebuilt(vectors, reflectors, y32),
        "y_fp16": replay_y_prebuilt(vectors, reflectors, y16),
    }
    torch.cuda.synchronize()

    build_timings = {
        "production_factor": timed(
            lambda: build_production_factors(reflectors, factors), repeats
        ),
        "y_fp32": timed(
            lambda: build_y(reflectors, y32, fp16=False), repeats
        ),
        "y_fp16": timed(
            lambda: build_y(reflectors, y16, fp16=True), repeats
        ),
    }
    replay_timings = {
        "production": timed(
            lambda: replay_production_prebuilt(
                vectors, reflectors, factors
            ),
            repeats,
        ),
        "y_fp32": timed(
            lambda: replay_y_prebuilt(vectors, reflectors, y32), repeats
        ),
        "y_fp16": timed(
            lambda: replay_y_prebuilt(vectors, reflectors, y16), repeats
        ),
    }
    end_to_end = {
        "production": timed(
            lambda: sub._e243_band32_sparse_wy_replay(
                vectors, reflectors
            ),
            repeats,
        ),
        "y_fp32": timed(
            lambda: replay_two_multiply(
                vectors, reflectors, fp16=False
            ),
            repeats,
        ),
        "y_fp16": timed(
            lambda: replay_two_multiply(vectors, reflectors, fp16=True),
            repeats,
        ),
    }

    correctness = {}
    for name, output in candidates.items():
        difference = (output - production).abs()
        good, message = check_implementation(band, (output, values))
        correctness[name] = {
            "max_abs_difference": float(difference.amax()),
            "mean_abs_difference": float(difference.mean()),
            "check": bool(good),
            "check_message": message,
        }

    result = {
        "batch": batch,
        "factor_bytes_per_matrix": 16 * 16 * 32 * 32 * 4,
        "y_fp32_bytes_per_matrix": 16 * 16 * 64 * 32 * 4,
        "y_fp16_bytes_per_matrix": 16 * 16 * 64 * 32 * 2,
        "build": build_timings,
        "replay": replay_timings,
        "end_to_end": end_to_end,
        "correctness": correctness,
    }
    for name in ("y_fp32", "y_fp16"):
        result["end_to_end"][name]["speedup"] = (
            end_to_end["production"]["median_ms"]
            / end_to_end[name]["median_ms"]
        )
    print("isolated", json.dumps(result), flush=True)
    return result


@torch.no_grad()
def parent_experiment(
    *,
    batch: int,
    n: int,
    cond: int,
    seed: int,
    profile: str,
    repeats: int,
) -> dict:
    matrix = generate_input(
        batch, n, cond, benchmark_input_seed(seed), profile
    )
    rows = {}
    for kind in ("production", "y_fp32", "y_fp16"):
        with patched_replay(kind):
            timing = timed(lambda: sub.custom_kernel(matrix), repeats)
            output = sub.custom_kernel(matrix)
            torch.cuda.synchronize()
        good, message = check_implementation(matrix, output)
        rows[kind] = {
            **timing,
            "check": bool(good),
            "check_message": message,
        }
        print(
            f"parent={profile}{n} variant={kind} "
            f"median_ms={timing['median_ms']:.6f} check={good} {message}",
            flush=True,
        )
    for kind in ("y_fp32", "y_fp16"):
        rows[kind]["speedup"] = (
            rows["production"]["median_ms"] / rows[kind]["median_ms"]
        )
    rows["case"] = {
        "batch": batch,
        "n": n,
        "cond": cond,
        "declared_seed": seed,
        "effective_seed": benchmark_input_seed(seed),
        "profile": profile,
    }
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode",
        choices=("compile", "isolated", "mixed512", "dense2048", "all"),
        default="all",
    )
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--json-out", type=Path)
    args = parser.parse_args()

    torch.cuda.set_device(0)
    started = time.time()
    # Compile both kernels without starting a timing run.
    reflectors = torch.empty((1, 512, 16, 64), device="cuda")
    y = allocate_y(1, fp16=False)
    build_y(reflectors, y, fp16=False)
    q = torch.empty((1, 512, 512), device="cuda")
    replay_y_prebuilt(q, reflectors, y)
    torch.cuda.synchronize()

    result = {
        "device": torch.cuda.get_device_name(0),
        "mode": args.mode,
        "block_cols": BLOCK_COLS,
        "replay_warps": REPLAY_WARPS,
    }
    if args.mode in ("isolated", "all"):
        result["isolated_mixed_band"] = isolated_experiment(args.repeats)
    if args.mode in ("mixed512", "all"):
        result["mixed512_parent"] = parent_experiment(
            batch=640,
            n=512,
            cond=2,
            seed=770001,
            profile="mixed",
            repeats=args.repeats,
        )
    if args.mode in ("dense2048", "all"):
        result["dense2048_parent"] = parent_experiment(
            batch=8,
            n=2048,
            cond=1,
            seed=224466,
            profile="dense",
            repeats=max(5, args.repeats // 2),
        )
    result["wall_seconds"] = time.time() - started
    print("summary", json.dumps(result), flush=True)
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
