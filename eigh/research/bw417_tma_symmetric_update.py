"""TMA tensor-descriptor sweep for independent compact symmetric-update tiles.

Unlike sparse-WY replay, each output tile here is written once and has no
cross-tile dependency.  Matrix, column-major panel, companion, and output all
use tensor descriptors; there is no dynamic TMA/pointer branch in the kernel.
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
    buffer = _TMA_WORKSPACES.get(size)
    if buffer is None or buffer.numel() < size:
        buffer = torch.empty(size, device="cuda", dtype=torch.uint8)
        _TMA_WORKSPACES[size] = buffer
    return buffer


@triton.jit
def _tma_compact_symmetric_update_kernel(
    matrix,
    panel,
    companion,
    output,
    batch_count: tl.constexpr,
    n: tl.constexpr,
    active_start,
    panel_rows,
    block: tl.constexpr,
    use_tf32x3: tl.constexpr,
):
    batch = tl.program_id(0)
    tile_m = tl.program_id(1)
    tile_n = tl.program_id(2)
    row_start = tile_m * block
    col_start = tile_n * block

    matrix_desc = tl.make_tensor_descriptor(
        matrix,
        shape=[batch_count * n, n],
        strides=[n, 1],
        block_shape=[block, block],
        padding_option="zero",
    )
    # The logical panel view is (batch,panel_rows,32), but its backing storage
    # is (batch,32,panel_rows).  Describe that contiguous rank-major storage
    # and transpose the loaded [32,block] tiles in registers/shared memory.
    panel_desc = tl.make_tensor_descriptor(
        panel,
        shape=[batch_count * 32, panel_rows],
        strides=[panel_rows, 1],
        block_shape=[32, block],
        padding_option="zero",
    )
    companion_desc = tl.make_tensor_descriptor(
        companion,
        shape=[batch_count * n, 32],
        strides=[32, 1],
        block_shape=[block, 32],
        padding_option="zero",
    )
    output_desc = tl.make_tensor_descriptor(
        output,
        shape=[batch_count * n, n],
        strides=[n, 1],
        block_shape=[block, block],
        padding_option="zero",
    )

    matrix_tile = tl.load_tensor_descriptor(
        matrix_desc, [batch * n + row_start, col_start]
    )
    panel_rows_tile = tl.trans(
        tl.load_tensor_descriptor(
            panel_desc,
            [batch * 32, row_start - active_start],
        )
    )
    panel_cols_tile = tl.trans(
        tl.load_tensor_descriptor(
            panel_desc,
            [batch * 32, col_start - active_start],
        )
    )
    companion_rows = tl.load_tensor_descriptor(
        companion_desc, [batch * n + row_start, 0]
    )
    companion_cols = tl.load_tensor_descriptor(
        companion_desc, [batch * n + col_start, 0]
    )

    if use_tf32x3:
        update = tl.dot(
            panel_rows_tile,
            tl.trans(companion_cols),
            input_precision="tf32x3",
        )
        update += tl.dot(
            companion_rows,
            tl.trans(panel_cols_tile),
            input_precision="tf32x3",
        )
    else:
        update = tl.dot(
            panel_rows_tile,
            tl.trans(companion_cols),
            input_precision="tf32",
        )
        update += tl.dot(
            companion_rows,
            tl.trans(panel_cols_tile),
            input_precision="tf32",
        )
    tl.store_tensor_descriptor(
        output_desc,
        [batch * n + row_start, col_start],
        matrix_tile - update,
    )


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


def make_inputs(batch: int, n: int, active_start: int, seed: int):
    generator = torch.Generator(device="cuda")
    generator.manual_seed(seed)
    matrix = torch.randn(
        (batch, n, n), device="cuda", generator=generator
    )
    panel_rows = n - active_start
    panel = torch.randn(
        (batch, 32, panel_rows), device="cuda", generator=generator
    ).transpose(1, 2)
    companion = torch.randn(
        (batch, n, 32), device="cuda", generator=generator
    )
    return matrix, panel, companion, panel_rows


@torch.no_grad()
def production_update(
    matrix: torch.Tensor,
    panel: torch.Tensor,
    companion: torch.Tensor,
    active_start: int,
    panel_rows: int,
) -> torch.Tensor:
    batch, n, _ = matrix.shape
    output = torch.empty_like(matrix)
    tiles = triton.cdiv(n, 64)
    sub._compact_symmetric_update_kernel[(batch, tiles, tiles)](
        matrix,
        panel,
        companion,
        output,
        n,
        active_start,
        panel_rows,
        block=64,
        use_tf32x3=True,
        num_warps=8,
        num_stages=2,
    )
    return output


@torch.no_grad()
def tma_update(
    matrix: torch.Tensor,
    panel: torch.Tensor,
    companion: torch.Tensor,
    active_start: int,
    panel_rows: int,
    *,
    block: int,
    warps: int,
    stages: int,
) -> torch.Tensor:
    batch, n, _ = matrix.shape
    output = torch.empty_like(matrix)
    tiles = triton.cdiv(n, block)
    _tma_compact_symmetric_update_kernel[(batch, tiles, tiles)](
        matrix,
        panel,
        companion,
        output,
        batch_count=batch,
        n=n,
        active_start=active_start,
        panel_rows=panel_rows,
        block=block,
        use_tf32x3=True,
        num_warps=warps,
        num_stages=stages,
    )
    return output


def config_name(config: dict) -> str:
    return f"b{config['block']}_w{config['warps']}_s{config['stages']}"


class _TMAUpdateAdapter:
    def __init__(self, configs_by_n: dict[int, dict]):
        self.configs_by_n = configs_by_n

    def __getitem__(self, ignored_grid):
        def launch(
            matrix,
            panel,
            companion,
            output,
            n,
            active_start,
            panel_rows,
            *,
            block,
            use_tf32x3,
            num_warps,
            num_stages,
        ):
            config = self.configs_by_n[int(n)]
            batch = matrix.shape[0]
            tiles = triton.cdiv(int(n), config["block"])
            _tma_compact_symmetric_update_kernel[(batch, tiles, tiles)](
                matrix,
                panel,
                companion,
                output,
                batch_count=batch,
                n=int(n),
                active_start=active_start,
                panel_rows=panel_rows,
                block=config["block"],
                use_tf32x3=use_tf32x3,
                num_warps=config["warps"],
                num_stages=config["stages"],
            )
        return launch


@contextmanager
def patched_update(configs_by_n: dict[int, dict] | None):
    original = sub._compact_symmetric_update_kernel
    if configs_by_n is not None:
        sub._compact_symmetric_update_kernel = _TMAUpdateAdapter(configs_by_n)
    try:
        yield
    finally:
        sub._compact_symmetric_update_kernel = original


@torch.no_grad()
def dense_to_band_stage(
    matrix: torch.Tensor,
    config: dict,
    repeats: int,
) -> dict:
    n = matrix.shape[-1]
    baseline_output = sub.dense_to_band32(
        matrix, precision="tf32x3", save_panels=True
    )
    with patched_update({n: config}):
        candidate_output = sub.dense_to_band32(
            matrix, precision="tf32x3", save_panels=True
        )
    torch.cuda.synchronize()
    band_difference = (
        candidate_output[0] - baseline_output[0]
    ).abs()
    panels_equal = all(
        torch.equal(left[1], right[1])
        and torch.equal(left[2], right[2])
        for left, right in zip(baseline_output[1], candidate_output[1])
    )
    baseline_timing = timed(
        lambda: sub.dense_to_band32(
            matrix, precision="tf32x3", save_panels=True
        ),
        repeats,
        warmup=1,
    )
    with patched_update({n: config}):
        candidate_timing = timed(
            lambda: sub.dense_to_band32(
                matrix, precision="tf32x3", save_panels=True
            ),
            repeats,
            warmup=1,
        )
    return {
        "batch": int(matrix.shape[0]),
        "n": int(n),
        "band_max_abs_difference": float(band_difference.amax()),
        "band_mean_abs_difference": float(band_difference.mean()),
        "panels_equal": panels_equal,
        "production": baseline_timing,
        "candidate": candidate_timing,
        "saving_fraction": 1.0
        - candidate_timing["median_ms"] / baseline_timing["median_ms"],
    }


def run_parent(data: torch.Tensor, configs: dict[int, dict] | None):
    with patched_update(configs):
        return sub.custom_kernel(data)


@torch.no_grad()
def paired_parent(
    data: torch.Tensor,
    configs: dict[int, dict],
    repeats: int,
) -> dict:
    for candidate in (None, configs, configs, None):
        output = run_parent(data, candidate)
        del output
    torch.cuda.synchronize()
    samples = {"production": [], "candidate": []}
    for repeat in range(repeats):
        order = (
            (("production", None), ("candidate", configs))
            if repeat % 2 == 0
            else (("candidate", configs), ("production", None))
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
    output = run_parent(data, configs)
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
        "saving_fraction": 1.0
        - rows["candidate"]["median_ms"] / rows["production"]["median_ms"],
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
    cases = {
        512: (51, 32, 417512),
        1024: (35, 32, 4171024),
        2048: (8, 32, 4172048),
    }
    configs = [
        {"block": block, "warps": warps, "stages": stages}
        for block, warps, stages in (
            (64, 4, 1),
            (64, 8, 1),
            (64, 8, 2),
            (64, 8, 3),
            (128, 4, 1),
            (128, 8, 1),
            (128, 8, 2),
            (128, 8, 3),
        )
    ]

    isolated = {}
    best_by_n = {}
    for n, (batch, active_start, seed) in cases.items():
        matrix, panel, companion, panel_rows = make_inputs(
            batch, n, active_start, seed
        )
        production_output = production_update(
            matrix, panel, companion, active_start, panel_rows
        )
        production_timing = timed(
            lambda: production_update(
                matrix, panel, companion, active_start, panel_rows
            ),
            args.repeats,
        )
        rows = {}
        for config in configs:
            name = config_name(config)
            timing = timed(
                lambda config=config: tma_update(
                    matrix,
                    panel,
                    companion,
                    active_start,
                    panel_rows,
                    **config,
                ),
                args.repeats,
            )
            row = {"config": config, "timing": timing}
            if timing["ok"]:
                output = tma_update(
                    matrix,
                    panel,
                    companion,
                    active_start,
                    panel_rows,
                    **config,
                )
                torch.cuda.synchronize()
                difference = (output - production_output).abs()
                row.update(
                    max_abs_difference=float(difference.amax()),
                    mean_abs_difference=float(difference.mean()),
                    finite=bool(torch.isfinite(output).all()),
                    saving_fraction=1.0
                    - timing["median_ms"] / production_timing["median_ms"],
                )
            rows[name] = row
        correct_rows = [
            (name, row)
            for name, row in rows.items()
            if row.get("finite", False)
            and row["max_abs_difference"] <= 1.0e-5
        ]
        correct_rows.sort(key=lambda item: item[1]["timing"]["median_ms"])
        if correct_rows:
            best_by_n[n] = correct_rows[0][1]["config"]
        isolated[str(n)] = {
            "batch": batch,
            "active_start": active_start,
            "panel_rows": panel_rows,
            "production": production_timing,
            "configs": rows,
            "best": correct_rows[0][0] if correct_rows else None,
        }

    eligible_n = [
        int(n)
        for n, row in isolated.items()
        if row["best"] is not None
        and row["configs"][row["best"]]["saving_fraction"] >= 0.05
    ]
    stages = {}
    parents = {}
    # n=512 is the shared leaf/update size used by both target parents.
    if 512 in eligible_n:
        stage_input = torch.randn((8, 512, 512), device="cuda")
        stage = dense_to_band_stage(
            stage_input, best_by_n[512], max(3, args.repeats // 2)
        )
        stages["n512_batch8"] = stage
        if (
            stage["band_max_abs_difference"] <= 1.0e-5
            and stage["saving_fraction"] >= 0.05
        ):
            configs_by_n = {512: best_by_n[512]}
            mixed = generate_input(
                640, 512, 2, benchmark_input_seed(770001), "mixed"
            )
            dense = generate_input(
                8, 2048, 1, benchmark_input_seed(224466), "dense"
            )
            parents["mixed512"] = paired_parent(
                mixed, configs_by_n, args.parent_repeats
            )
            parents["dense2048"] = paired_parent(
                dense, configs_by_n, args.parent_repeats
            )

    result = {
        "device": torch.cuda.get_device_name(0),
        "descriptor_inputs": ["matrix", "panel", "companion", "output"],
        "independent_output_tiles": True,
        "isolated": isolated,
        "eligible_5pct_n": eligible_n,
        "dense_to_band_stages": stages,
        "parents": parents,
        "wall_seconds": time.time() - started,
    }
    print(json.dumps(result), flush=True)
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
