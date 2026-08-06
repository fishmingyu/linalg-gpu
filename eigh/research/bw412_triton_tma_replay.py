"""Triton TMA experiment for the E243 n=512 sparse-WY replay.

Sparse V cannot be represented by one tensor descriptor: both its base and
its diagonal lane shift depend on reflector rank.  This prototype therefore
uses standard masked loads for V, while the contiguous Q[64, C] and T[32, 32]
tiles use ``make/load/store_tensor_descriptor``.  Boundary Q tiles retain the
standard masked path because TMA stores cannot safely express partial stores.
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
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


_TMA_WORKSPACES: dict[int, torch.Tensor] = {}


def _tma_allocator(size: int, alignment: int, stream):
    """Persistent default-stream workspace for runtime tensor descriptors."""
    allocation = _TMA_WORKSPACES.get(size)
    if allocation is None or allocation.numel() < size:
        allocation = torch.empty(size, device="cuda", dtype=torch.uint8)
        _TMA_WORKSPACES[size] = allocation
    return allocation


@triton.jit
def _sparse_wy_step(
    q,
    reflectors,
    factors,
    q_desc,
    factor_desc,
    batch,
    column_tile,
    window_id,
    spatial_block,
    block_cols: tl.constexpr,
    use_q_tma: tl.constexpr,
    tma_factor: tl.constexpr,
):
    local_row = tl.arange(0, 64)
    rank = tl.arange(0, 32)
    local_col = tl.arange(0, block_cols)
    columns = column_tile * block_cols + local_col
    column_mask = columns < 512
    q_base = batch * 512 * 512

    high_column = 509 - window_id * 32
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

    factor_row = (
        ((batch * 16 + window_id) * 16 + spatial_block) * 32
    )
    if tma_factor:
        triangular = tl.load_tensor_descriptor(
            factor_desc, [factor_row, 0]
        )
    else:
        triangular = tl.load(
            factors
            + factor_row * 32
            + rank[:, None] * 32
            + rank[None, :]
        )

    rows = union_start + local_row
    row_mask = (rows >= 0) & (rows < 512)
    if use_q_tma:
        tile = tl.load_tensor_descriptor(
            q_desc,
            [batch * 512 + union_start, column_tile * block_cols],
        )
    else:
        tile = tl.load(
            q + q_base + rows[:, None] * 512 + columns[None, :],
            mask=row_mask[:, None] & column_mask[None, :],
            other=0.0,
        )

    projection = tl.dot(
        tl.trans(vectors), tile, input_precision="tf32x3"
    )
    transformed = tl.dot(
        tl.trans(triangular),
        projection,
        input_precision="tf32x3",
    )
    tile -= tl.dot(vectors, transformed, input_precision="tf32x3")

    # A descriptor store is asynchronous and the ordinary Triton API exposes
    # no TMA store-group wait.  Use the generic store so the next dependent
    # descriptor load can at least observe normal program order; Gluon is
    # required if an explicit async store/wait pipeline is ultimately needed.
    tl.store(
        q + q_base + rows[:, None] * 512 + columns[None, :],
        tile,
        mask=row_mask[:, None] & column_mask[None, :],
    )
    if use_q_tma:
        tl.debug_barrier()


@triton.jit
def _tma_sparse_wy_replay_kernel(
    q,
    reflectors,
    factors,
    batch_count: tl.constexpr,
    block_cols: tl.constexpr,
    tma_q: tl.constexpr,
    tma_factor: tl.constexpr,
):
    batch = tl.program_id(0)
    column_tile = tl.program_id(1)
    q_desc = tl.make_tensor_descriptor(
        q,
        shape=[batch_count * 512, 512],
        strides=[512, 1],
        block_shape=[64, block_cols],
        padding_option="zero",
    )
    factor_desc = tl.make_tensor_descriptor(
        factors,
        shape=[batch_count * 16 * 16 * 32, 32],
        strides=[32, 1],
        block_shape=[32, 32],
        padding_option="zero",
    )

    if tma_q:
        # Window 0 consists only of the upper boundary tile.
        _sparse_wy_step(
            q, reflectors, factors, q_desc, factor_desc,
            batch, column_tile, 0, 0,
            block_cols=block_cols, use_q_tma=False,
            tma_factor=tma_factor,
        )
        # Windows 1..14 have `window` interior tiles followed by one upper
        # boundary tile.  No descriptor/pointer values merge through a branch.
        for window_id in tl.range(1, 15):
            for spatial_block in tl.range(0, window_id):
                _sparse_wy_step(
                    q, reflectors, factors, q_desc, factor_desc,
                    batch, column_tile, window_id, spatial_block,
                    block_cols=block_cols, use_q_tma=True,
                    tma_factor=tma_factor,
                )
            _sparse_wy_step(
                q, reflectors, factors, q_desc, factor_desc,
                batch, column_tile, window_id, window_id,
                block_cols=block_cols, use_q_tma=False,
                tma_factor=tma_factor,
            )
        # Window 15 has both a lower and upper boundary tile.
        _sparse_wy_step(
            q, reflectors, factors, q_desc, factor_desc,
            batch, column_tile, 15, 0,
            block_cols=block_cols, use_q_tma=False,
            tma_factor=tma_factor,
        )
        for spatial_block in tl.range(1, 15):
            _sparse_wy_step(
                q, reflectors, factors, q_desc, factor_desc,
                batch, column_tile, 15, spatial_block,
                block_cols=block_cols, use_q_tma=True,
                tma_factor=tma_factor,
            )
        _sparse_wy_step(
            q, reflectors, factors, q_desc, factor_desc,
            batch, column_tile, 15, 15,
            block_cols=block_cols, use_q_tma=False,
            tma_factor=tma_factor,
        )
    else:
        for window_id in tl.range(0, 16):
            for spatial_block in tl.range(0, window_id + 1):
                _sparse_wy_step(
                    q, reflectors, factors, q_desc, factor_desc,
                    batch, column_tile, window_id, spatial_block,
                    block_cols=block_cols, use_q_tma=False,
                    tma_factor=tma_factor,
                )


def allocate_factors(batch: int) -> torch.Tensor:
    return torch.empty(
        (batch, 16, 16, 32, 32), device="cuda", dtype=torch.float32
    )


@torch.no_grad()
def build_factors(reflectors: torch.Tensor, factors: torch.Tensor) -> None:
    sub._e243_build_band32_sparse_wy_kernel[
        (reflectors.shape[0], 16, 16)
    ](
        reflectors,
        factors,
        num_warps=4,
        num_stages=1,
    )


@torch.no_grad()
def replay_prebuilt(
    vectors: torch.Tensor,
    reflectors: torch.Tensor,
    factors: torch.Tensor,
    *,
    block_cols: int,
    warps: int,
    stages: int,
    tma_q: bool,
    tma_factor: bool,
) -> torch.Tensor:
    output = vectors.clone()
    if tma_q or tma_factor:
        _tma_sparse_wy_replay_kernel[
            (vectors.shape[0], triton.cdiv(512, block_cols))
        ](
            output,
            reflectors,
            factors,
            batch_count=vectors.shape[0],
            block_cols=block_cols,
            tma_q=tma_q,
            tma_factor=tma_factor,
            num_warps=warps,
            num_stages=stages,
        )
    else:
        sub._e243_band32_sparse_wy_replay_kernel[
            (vectors.shape[0], triton.cdiv(512, block_cols))
        ](
            output,
            reflectors,
            factors,
            block_cols=block_cols,
            num_warps=warps,
            num_stages=stages,
        )
    return output


@torch.no_grad()
def replay_total(
    vectors: torch.Tensor,
    reflectors: torch.Tensor,
    **config,
) -> torch.Tensor:
    factors = allocate_factors(vectors.shape[0])
    build_factors(reflectors, factors)
    return replay_prebuilt(vectors, reflectors, factors, **config)


def timed(function, repeats: int, warmup: int = 3) -> dict:
    try:
        for _ in range(warmup):
            output = function()
            del output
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
            samples.append(begin.elapsed_time(end))
            del output
        return {
            "ok": True,
            "median_ms": statistics.median(samples),
            "minimum_ms": min(samples),
            "mean_ms": statistics.mean(samples),
            "samples_ms": samples,
        }
    except Exception as error:
        torch.cuda.synchronize()
        return {
            "ok": False,
            "exception_type": type(error).__name__,
            "exception": str(error),
        }


@torch.no_grad()
def prepare_band51():
    data = generate_input(
        640, 512, 2, benchmark_input_seed(770001), "mixed"
    )
    band = data[sub.mixed_profile_masks(data)["band"]].contiguous()
    tridiagonal, reflectors = sub._e214_band32_to_tridiagonal_n512(band)
    count = band.shape[0]
    vectors = torch.empty_like(band)
    values = torch.empty((count, 512), device=band.device)
    workspace = torch.empty_like(band)
    sub._e187_mixed_tridiag24_kernel().launch(
        (count, 1, 1),
        (512, 1, 1),
        (tridiagonal, vectors, values, workspace),
    )
    vectors = sub._band16_repair_twisted512(
        vectors, values, gap=1.0e-4
    )
    return band, vectors, values, reflectors


def config_name(config: dict) -> str:
    mode = (
        "tma_qt"
        if config["tma_q"] and config["tma_factor"]
        else "tma_q"
        if config["tma_q"]
        else "tma_t"
        if config["tma_factor"]
        else "standard"
    )
    return (
        f"{mode}_c{config['block_cols']}_w{config['warps']}"
        f"_s{config['stages']}"
    )


@contextmanager
def patched_replay(config: dict | None):
    original = sub._e243_band32_sparse_wy_replay
    if config is not None:
        sub._e243_band32_sparse_wy_replay = (
            lambda vectors, reflectors: replay_total(
                vectors, reflectors, **config
            )
        )
    try:
        yield
    finally:
        sub._e243_band32_sparse_wy_replay = original


def run_parent(data: torch.Tensor, config: dict | None):
    with patched_replay(config):
        return sub.custom_kernel(data)


@torch.no_grad()
def paired_parent(
    data: torch.Tensor, config: dict, repeats: int
) -> dict:
    for candidate in (None, config, config, None):
        output = run_parent(data, candidate)
        del output
    torch.cuda.synchronize()
    samples = {"production": [], "candidate": []}
    for repeat in range(repeats):
        order = (
            (("production", None), ("candidate", config))
            if repeat % 2 == 0
            else (("candidate", config), ("production", None))
        )
        for name, candidate in order:
            clear_l2_cache()
            begin = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            begin.record()
            output = run_parent(data, candidate)
            end.record()
            end.synchronize()
            samples[name].append(begin.elapsed_time(end))
            del output
    output = run_parent(data, config)
    torch.cuda.synchronize()
    good, message = check_implementation(data, output)
    rows = {}
    for name in ("production", "candidate"):
        rows[name] = {
            "median_ms": statistics.median(samples[name]),
            "minimum_ms": min(samples[name]),
            "mean_ms": statistics.mean(samples[name]),
            "samples_ms": samples[name],
        }
    return {
        **rows,
        "saving_ms": rows["production"]["median_ms"]
        - rows["candidate"]["median_ms"],
        "check": bool(good),
        "check_message": message,
    }


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--parent-repeats", type=int, default=5)
    parser.add_argument("--json-out", type=Path)
    args = parser.parse_args()

    torch.cuda.set_device(0)
    triton.set_allocator(_tma_allocator)
    started = time.time()
    band, vectors, values, reflectors = prepare_band51()
    if vectors.shape[0] != 51:
        raise RuntimeError(f"expected band51, got {vectors.shape[0]}")
    factors = allocate_factors(vectors.shape[0])
    build_factors(reflectors, factors)
    production_output = sub._e243_band32_sparse_wy_replay(
        vectors, reflectors
    )
    torch.cuda.synchronize()

    build_timing = timed(
        lambda: build_factors(reflectors, factors), args.repeats
    )
    production_replay = timed(
        lambda: replay_prebuilt(
            vectors,
            reflectors,
            factors,
            block_cols=64,
            warps=8,
            stages=1,
            tma_q=False,
            tma_factor=False,
        ),
        args.repeats,
    )
    production_total = timed(
        lambda: sub._e243_band32_sparse_wy_replay(
            vectors, reflectors
        ),
        args.repeats,
    )

    configs = []
    # Standard loads establish whether tile/launch changes alone help.
    for block_cols, warps in ((32, 4), (32, 8), (64, 4), (64, 8), (128, 8)):
        configs.append(
            dict(
                block_cols=block_cols,
                warps=warps,
                stages=1,
                tma_q=False,
                tma_factor=False,
            )
        )
    # TMA scans focus on legal 32/64-column descriptor blocks.  Stage count
    # is meaningful only for the descriptor path's producer pipeline.
    for block_cols, warps, stages in (
        (32, 4, 1),
        (32, 8, 1),
        (64, 4, 1),
        (64, 8, 1),
        (64, 8, 2),
        (64, 8, 3),
    ):
        for tma_q, tma_factor in ((True, False), (True, True)):
            configs.append(
                dict(
                    block_cols=block_cols,
                    warps=warps,
                    stages=stages,
                    tma_q=tma_q,
                    tma_factor=tma_factor,
                )
            )

    rows = {}
    for config in configs:
        name = config_name(config)
        replay_timing = timed(
            lambda config=config: replay_prebuilt(
                vectors, reflectors, factors, **config
            ),
            args.repeats,
        )
        total_timing = timed(
            lambda config=config: replay_total(
                vectors, reflectors, **config
            ),
            args.repeats,
        )
        row = {
            "config": config,
            "replay": replay_timing,
            "total": total_timing,
        }
        if replay_timing["ok"]:
            output = replay_prebuilt(
                vectors, reflectors, factors, **config
            )
            torch.cuda.synchronize()
            difference = (output - production_output).abs()
            good, message = check_implementation(band, (output, values))
            row.update(
                max_abs_difference=float(difference.amax()),
                mean_abs_difference=float(difference.mean()),
                check=bool(good),
                check_message=message,
            )
        rows[name] = row

    eligible = [
        (name, row)
        for name, row in rows.items()
        if row.get("check", False)
        and row["total"]["ok"]
        and row["total"]["median_ms"]
        <= 0.95 * production_total["median_ms"]
        and row["config"]["tma_q"]
    ]
    eligible.sort(key=lambda item: item[1]["total"]["median_ms"])
    parent_results = {}
    if eligible:
        best_name, best_row = eligible[0]
        best_config = best_row["config"]
        mixed = generate_input(
            640, 512, 2, benchmark_input_seed(770001), "mixed"
        )
        dense = generate_input(
            8, 2048, 1, benchmark_input_seed(224466), "dense"
        )
        parent_results["selected"] = best_name
        parent_results["mixed512"] = paired_parent(
            mixed, best_config, args.parent_repeats
        )
        parent_results["dense2048"] = paired_parent(
            dense, best_config, args.parent_repeats
        )

    result = {
        "device": torch.cuda.get_device_name(0),
        "band_batch": int(vectors.shape[0]),
        "sparse_v_descriptor": False,
        "sparse_v_reason": (
            "rank-dependent reflector base and diagonal lane shift are not "
            "representable by one affine tensor descriptor"
        ),
        "q_tma_load_tiles": 119,
        "q_standard_boundary_tiles": 17,
        "q_store_mode": "standard_tl_store",
        "descriptor_runtime_allocator_required": True,
        "dynamic_mixed_path_compile_evidence": (
            "Triton 3.7.1 RemoveLayoutConversions failed with an SSA "
            "dominance error when descriptor and pointer-loaded Q tiles "
            "merged through a runtime scf.if"
        ),
        "descriptor_store_ordering_evidence": (
            "descriptor TMA store followed by the next overlapping WY load "
            "was incorrect because ordinary Triton exposes no store_wait; "
            "TMA load plus generic store is correct"
        ),
        "builder": build_timing,
        "production_replay": production_replay,
        "production_total": production_total,
        "configs": rows,
        "eligible_5pct": [name for name, _ in eligible],
        "parents": parent_results,
        "wall_seconds": time.time() - started,
    }
    print(json.dumps(result), flush=True)
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
