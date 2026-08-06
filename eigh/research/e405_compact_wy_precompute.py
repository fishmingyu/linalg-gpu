"""Precompute U = V @ T.T for generic compact-WY replay.

Production applies one panel as::

    P = V.T @ Q
    Q = Q - V @ (T.T @ P)

This experiment moves the small control multiplication out of every Q-column
tile::

    U = V @ T.T                 # once per matrix/panel
    P = V.T @ Q                 # once per Q-column tile
    Q = Q - U @ P

The U builder, allocation, and global-memory traffic are included in every
candidate timing.  Nothing in submission.py is modified.
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path
from typing import Any, Callable

import torch
import triton
import triton.language as tl

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


@triton.jit
def _e405_build_u_kernel(
    saved,
    triangular,
    u,
    n: tl.constexpr,
    panel_total: tl.constexpr,
    panel_width: tl.constexpr,
    block_rows: tl.constexpr,
):
    batch = tl.program_id(0)
    panel_id = tl.program_id(1)
    row_tile = tl.program_id(2)
    panel_start = panel_id * panel_width
    panel_count = tl.minimum(panel_width, n - 2 - panel_start)
    active_start = panel_start + 1
    panel_rows = n - active_start
    local_rows = row_tile * block_rows + tl.arange(0, block_rows)
    rank = tl.arange(0, panel_width)
    v_mask = (
        (local_rows[:, None] < panel_rows)
        & (rank[None, :] < panel_count)
        & (local_rows[:, None] >= rank[None, :])
    )
    offset = (
        batch * n * n + panel_start * n + active_start
        + local_rows[:, None] + rank[None, :] * n
    )
    v = tl.load(saved + offset, mask=v_mask, other=0.0)
    triangular_transpose = tl.load(
        triangular
        + batch * panel_total * panel_width * panel_width
        + panel_id * panel_width * panel_width
        + rank[None, :] * panel_width
        + rank[:, None]
    )
    product = tl.dot(v, triangular_transpose, input_precision="ieee")
    # U is generally not lower trapezoidal even though V is.  Store all live
    # panel rows; only out-of-range reflector columns remain masked.
    tl.store(
        u + offset,
        product,
        mask=(local_rows[:, None] < panel_rows)
        & (rank[None, :] < panel_count),
    )


@triton.jit
def _e405_two_product_replay_kernel(
    q,
    saved,
    u,
    n: tl.constexpr,
    active_start,
    panel_rows,
    panel_offset,
    panel_count,
    panel_width: tl.constexpr,
    block_rows: tl.constexpr,
    block_cols: tl.constexpr,
):
    batch = tl.program_id(0)
    tile_col = tl.program_id(1)
    rank = tl.arange(0, panel_width)
    cols = tile_col * block_cols + tl.arange(0, block_cols)
    column_mask = cols < n
    projection = tl.zeros((panel_width, block_cols), tl.float32)
    for current in tl.range(0, panel_rows, block_rows, num_stages=1):
        local_rows = current + tl.arange(0, block_rows)
        rows = active_start + local_rows
        v_mask = (
            (local_rows[None, :] < panel_rows)
            & (rank[:, None] < panel_count)
            & (local_rows[None, :] >= rank[:, None])
        )
        v_transpose = tl.load(
            saved + batch * n * n + panel_offset
            + local_rows[None, :] + rank[:, None] * n,
            mask=v_mask,
            other=0.0,
        )
        q_tile = tl.load(
            q + batch * n * n + rows[:, None] * n + cols[None, :],
            mask=(local_rows[:, None] < panel_rows)
            & column_mask[None, :],
            other=0.0,
        )
        projection += tl.dot(
            v_transpose, q_tile, input_precision="ieee"
        )

    for current in tl.range(0, panel_rows, block_rows):
        local_rows = current + tl.arange(0, block_rows)
        rows = active_start + local_rows
        u_tile = tl.load(
            u + batch * n * n + panel_offset
            + local_rows[:, None] + rank[None, :] * n,
            mask=(local_rows[:, None] < panel_rows)
            & (rank[None, :] < panel_count),
            other=0.0,
        )
        q_tile = tl.load(
            q + batch * n * n + rows[:, None] * n + cols[None, :],
            mask=(local_rows[:, None] < panel_rows)
            & column_mask[None, :],
            other=0.0,
        )
        q_tile -= tl.dot(u_tile, projection, input_precision="ieee")
        tl.store(
            q + batch * n * n + rows[:, None] * n + cols[None, :],
            q_tile,
            mask=(local_rows[:, None] < panel_rows)
            & column_mask[None, :],
        )


def _form_triangular(saved: torch.Tensor) -> torch.Tensor:
    batch, n, _ = saved.shape
    panel_width = 32
    panel_total = (n - 2 + panel_width - 1) // panel_width
    triangular = torch.empty(
        (batch, panel_total, panel_width, panel_width),
        device=saved.device,
        dtype=saved.dtype,
    )
    sub._householder_compact_t16_kernel[(batch, panel_total)](
        saved,
        triangular,
        n,
        panel_total,
        panel_width=panel_width,
        block_rows=32,
        num_warps=4,
        num_stages=2,
    )
    return triangular


@torch.no_grad()
def replay_precomputed_config(
    vectors: torch.Tensor,
    saved: torch.Tensor,
    *,
    builder_rows: int = 32,
    replay_cols: int = 64,
    builder_warps: int = 4,
    replay_warps: int = 4,
) -> torch.Tensor:
    batch, n, _ = vectors.shape
    panel_width = 32
    panel_total = (n - 2 + panel_width - 1) // panel_width
    triangular = _form_triangular(saved)
    # Match the packed saved layout so panel pointer arithmetic stays cheap.
    # Allocation and the full U write/read are deliberately inside timing.
    u = torch.empty_like(saved)
    _e405_build_u_kernel[
        (batch, panel_total, triton.cdiv(n, builder_rows))
    ](
        saved,
        triangular,
        u,
        n,
        panel_total,
        panel_width=panel_width,
        block_rows=builder_rows,
        num_warps=builder_warps,
        num_stages=1,
    )
    for panel_id in range(panel_total - 1, -1, -1):
        panel_start = panel_id * panel_width
        panel_count = min(panel_width, n - 2 - panel_start)
        active_start = panel_start + 1
        panel_rows = n - active_start
        _e405_two_product_replay_kernel[
            (batch, triton.cdiv(n, replay_cols))
        ](
            vectors,
            saved,
            u,
            n,
            active_start,
            panel_rows,
            panel_start * n + active_start,
            panel_count,
            panel_width=panel_width,
            block_rows=32,
            block_cols=replay_cols,
            num_warps=replay_warps,
            num_stages=1,
        )
    return vectors


@torch.no_grad()
def replay_precomputed(
    vectors: torch.Tensor, saved: torch.Tensor
) -> torch.Tensor:
    return replay_precomputed_config(vectors, saved)


def timed(
    function: Callable[[], Any], *, repeats: int = 7, warmup: int = 3
) -> tuple[float, list[float], Any]:
    output = None
    for _ in range(warmup):
        output = function()
        del output
    torch.cuda.synchronize()
    samples: list[float] = []
    for _ in range(repeats):
        clear_l2_cache()
        begin = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        begin.record()
        output = function()
        end.record()
        end.synchronize()
        samples.append(begin.elapsed_time(end))
    return statistics.median(samples), samples, output


def capture_mixed_replays(data: torch.Tensor) -> tuple[Any, list[dict[str, Any]]]:
    original = sub._tensor_wy_backtransform_saved_
    captures: list[dict[str, Any]] = []

    def wrapper(vectors: torch.Tensor, saved: torch.Tensor) -> torch.Tensor:
        if vectors.shape[-1] in (256, 320):
            captures.append(
                {
                    "shape": list(vectors.shape),
                    "vectors": vectors.clone(),
                    "saved": saved.clone(),
                }
            )
        return original(vectors, saved)

    sub._tensor_wy_backtransform_saved_ = wrapper
    try:
        output = sub.custom_kernel(data)
        torch.cuda.synchronize()
    finally:
        sub._tensor_wy_backtransform_saved_ = original
    return output, captures


def isolated(
    captures: list[dict[str, Any]], repeats: int
) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    configs = (
        (32, 64, 4, 4),
        (64, 64, 4, 4),
        (32, 128, 4, 4),
        (64, 128, 4, 4),
    )
    for call_id, capture in enumerate(captures):
        raw = capture["vectors"]
        saved = capture["saved"]
        reference = sub._tensor_wy_backtransform_saved_(raw.clone(), saved)
        baseline_ms, baseline_samples, _ = timed(
            lambda: sub._tensor_wy_backtransform_saved_(raw.clone(), saved),
            repeats=repeats,
        )
        row: dict[str, Any] = {
            "call": call_id,
            "shape": capture["shape"],
            "baseline_ms": baseline_ms,
            "baseline_samples_ms": baseline_samples,
            "configs": [],
        }
        for builder_rows, replay_cols, builder_warps, replay_warps in configs:
            config: dict[str, Any] = {
                "builder_rows": builder_rows,
                "replay_cols": replay_cols,
                "builder_warps": builder_warps,
                "replay_warps": replay_warps,
            }
            try:
                function = lambda br=builder_rows, rc=replay_cols, bw=builder_warps, rw=replay_warps: replay_precomputed_config(
                    raw.clone(), saved,
                    builder_rows=br,
                    replay_cols=rc,
                    builder_warps=bw,
                    replay_warps=rw,
                )
                candidate_ms, samples, output = timed(
                    function, repeats=repeats
                )
                difference = (output - reference).abs()
                config.update(
                    {
                        "status": "ok",
                        "ms": candidate_ms,
                        "samples_ms": samples,
                        "speedup": baseline_ms / candidate_ms,
                        "amax_diff": difference.amax().item(),
                        "mean_diff": difference.mean().item(),
                    }
                )
            except Exception as error:
                config.update({"status": "error", "error": repr(error)})
            row["configs"].append(config)
        results.append(row)
    return results


def parent_paired_ab(data: torch.Tensor, repeats: int) -> dict[str, Any]:
    original = sub._tensor_wy_backtransform_saved_

    def run(candidate: bool):
        sub._tensor_wy_backtransform_saved_ = (
            replay_precomputed if candidate else original
        )
        try:
            return sub.custom_kernel(data)
        finally:
            sub._tensor_wy_backtransform_saved_ = original

    for _ in range(3):
        run(False)
        run(True)
    torch.cuda.synchronize()
    a_samples: list[float] = []
    b_samples: list[float] = []
    a_output = None
    b_output = None
    for repeat in range(repeats):
        for candidate in ((False, True) if repeat % 2 == 0 else (True, False)):
            clear_l2_cache()
            begin = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            begin.record()
            output = run(candidate)
            end.record()
            end.synchronize()
            sample = begin.elapsed_time(end)
            if candidate:
                b_samples.append(sample)
                b_output = output
            else:
                a_samples.append(sample)
                a_output = output
    a_ms = statistics.median(a_samples)
    b_ms = statistics.median(b_samples)
    difference = (b_output[0] - a_output[0]).abs()
    return {
        "baseline_ms": a_ms,
        "baseline_samples_ms": a_samples,
        "candidate_ms": b_ms,
        "candidate_samples_ms": b_samples,
        "speedup": a_ms / b_ms,
        "q_amax_diff": difference.amax().item(),
        "q_mean_diff": difference.mean().item(),
        "checker": check_implementation(data, b_output),
    }


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--parent", action="store_true")
    parser.add_argument(
        "--json-out", type=Path,
        default=Path("results/e405_compact_wy_precompute.json"),
    )
    args = parser.parse_args()
    declared_seed = 770001
    actual_seed = benchmark_input_seed(declared_seed)
    data = generate_input(640, 512, 2, actual_seed, "mixed")
    baseline_output, captures = capture_mixed_replays(data)
    result: dict[str, Any] = {
        "device": torch.cuda.get_device_name(),
        "declared_seed": declared_seed,
        "actual_seed": actual_seed,
        "baseline_checker": check_implementation(data, baseline_output),
        "capture_shapes": [entry["shape"] for entry in captures],
        "isolated": isolated(captures, args.repeats),
    }
    for row in result["isolated"]:
        print(json.dumps(row), flush=True)
    best_speedup = max(
        config.get("speedup", 0.0)
        for row in result["isolated"]
        for config in row["configs"]
    )
    result["best_isolated_speedup"] = best_speedup
    # The task's kill criterion: do not spend a long parent run if the full
    # builder-inclusive isolated path cannot beat production.
    if args.parent and best_speedup > 1.0:
        result["parent"] = parent_paired_ab(data, args.repeats)
        print(f"parent={result['parent']}", flush=True)
    elif args.parent:
        result["parent_skipped"] = (
            "kill criterion: no builder-inclusive isolated speedup"
        )
    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
