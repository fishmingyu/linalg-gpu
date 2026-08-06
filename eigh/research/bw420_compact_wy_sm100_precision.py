"""Compact-WY IEEE-to-SM100 tensor precision experiment.

Only the three replay dot products change precision.  Triangular construction,
tile shape, resource configuration, launch order, and parent algorithms remain
unchanged.  Triton 3.7.1 supports IEEE, TF32x3, and TF32 for NVIDIA f32 dot;
BF16x6 is recorded as unavailable rather than emulated with a different API.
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
from research.bw416_triton_sm100_resource_sweep import (
    capture_replays,
    form_triangular,
    resource_audit,
)
from utils import clear_l2_cache


PRECISIONS = {0: "ieee", 1: "tf32x3", 2: "tf32"}


@triton.jit
def _compact_wy_precision_kernel(
    q,
    panel,
    triangular,
    n: tl.constexpr,
    active_start,
    panel_rows,
    panel_batch_stride,
    panel_offset,
    panel_column_stride,
    panel_count,
    support_start,
    triangular_batch_stride,
    triangular_offset,
    panel_width: tl.constexpr,
    masked_support: tl.constexpr,
    projection_stages: tl.constexpr,
    block_rows: tl.constexpr,
    block_cols: tl.constexpr,
    precision_mode: tl.constexpr,
):
    batch = tl.program_id(0)
    tile_col = tl.program_id(1)
    rank = tl.arange(0, panel_width)
    cols = tile_col * block_cols + tl.arange(0, block_cols)
    column_mask = cols < n

    projection = tl.zeros((panel_width, block_cols), tl.float32)
    for current in tl.range(
        0,
        panel_rows,
        block_rows,
        num_stages=projection_stages,
    ):
        local_rows = current + tl.arange(0, block_rows)
        rows = active_start + local_rows
        panel_mask = (
            (local_rows[None, :] < panel_rows)
            & (rank[:, None] < panel_count)
        )
        if masked_support:
            panel_mask &= (
                local_rows[None, :] >= support_start + rank[:, None]
            )
        v_transpose = tl.load(
            panel + batch * panel_batch_stride + panel_offset
            + local_rows[None, :]
            + rank[:, None] * panel_column_stride,
            mask=panel_mask,
            other=0.0,
        )
        q_tile = tl.load(
            q + batch * n * n + rows[:, None] * n + cols[None, :],
            mask=(local_rows[:, None] < panel_rows)
            & column_mask[None, :],
            other=0.0,
        )
        if precision_mode == 0:
            projection += tl.dot(
                v_transpose, q_tile, input_precision="ieee"
            )
        elif precision_mode == 1:
            projection += tl.dot(
                v_transpose, q_tile, input_precision="tf32x3"
            )
        else:
            projection += tl.dot(
                v_transpose, q_tile, input_precision="tf32"
            )

    triangular_transpose = tl.load(
        triangular + batch * triangular_batch_stride + triangular_offset
        + rank[None, :] * panel_width + rank[:, None]
    )
    if precision_mode == 0:
        transformed = tl.dot(
            triangular_transpose, projection, input_precision="ieee"
        )
    elif precision_mode == 1:
        transformed = tl.dot(
            triangular_transpose, projection, input_precision="tf32x3"
        )
    else:
        transformed = tl.dot(
            triangular_transpose, projection, input_precision="tf32"
        )

    for current in tl.range(0, panel_rows, block_rows):
        local_rows = current + tl.arange(0, block_rows)
        rows = active_start + local_rows
        panel_mask = (
            (local_rows[:, None] < panel_rows)
            & (rank[None, :] < panel_count)
        )
        if masked_support:
            panel_mask &= (
                local_rows[:, None] >= support_start + rank[None, :]
            )
        v = tl.load(
            panel + batch * panel_batch_stride + panel_offset
            + local_rows[:, None]
            + rank[None, :] * panel_column_stride,
            mask=panel_mask,
            other=0.0,
        )
        q_tile = tl.load(
            q + batch * n * n + rows[:, None] * n + cols[None, :],
            mask=(local_rows[:, None] < panel_rows)
            & column_mask[None, :],
            other=0.0,
        )
        if precision_mode == 0:
            update = tl.dot(v, transformed, input_precision="ieee")
        elif precision_mode == 1:
            update = tl.dot(v, transformed, input_precision="tf32x3")
        else:
            update = tl.dot(v, transformed, input_precision="tf32")
        tl.store(
            q + batch * n * n + rows[:, None] * n + cols[None, :],
            q_tile - update,
            mask=(local_rows[:, None] < panel_rows)
            & column_mask[None, :],
        )


def timed(function, repeats: int, warmup: int = 2) -> dict:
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
        "median_ms": statistics.median(samples),
        "minimum_ms": min(samples),
        "mean_ms": statistics.mean(samples),
        "samples_ms": samples,
    }


def paired_isolated(baseline, candidate, pairs: int) -> dict:
    baseline()
    candidate()
    torch.cuda.synchronize()
    samples = {"production": [], "candidate": []}
    for pair in range(pairs):
        order = (
            (("production", baseline), ("candidate", candidate))
            if pair % 2 == 0
            else (("candidate", candidate), ("production", baseline))
        )
        for name, function in order:
            clear_l2_cache()
            begin = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            begin.record()
            output = function()
            end.record()
            end.synchronize()
            samples[name].append(begin.elapsed_time(end))
            del output
    production = statistics.median(samples["production"])
    candidate_time = statistics.median(samples["candidate"])
    return {
        "production_median_ms": production,
        "candidate_median_ms": candidate_time,
        "speedup": production / candidate_time,
        "samples_ms": samples,
    }


def panel_arguments(
    q: torch.Tensor,
    saved: torch.Tensor,
    triangular: torch.Tensor,
    panel_id: int,
):
    batch, n, _ = q.shape
    panel_width = 32
    panel_total = (n - 2 + panel_width - 1) // panel_width
    panel_start = panel_id * panel_width
    panel_count = min(panel_width, n - 2 - panel_start)
    active_start = panel_start + 1
    panel_rows = n - active_start
    return (
        q,
        saved,
        triangular,
        n,
        active_start,
        panel_rows,
        n * n,
        panel_start * n + active_start,
        n,
        panel_count,
        0,
        panel_total * panel_width * panel_width,
        panel_id * panel_width * panel_width,
    )


def launch_options(precision_mode: int) -> dict:
    return {
        "panel_width": 32,
        "masked_support": True,
        "projection_stages": 1,
        "block_rows": 32,
        "block_cols": 64,
        "precision_mode": precision_mode,
        "num_warps": 4,
        "num_stages": 1,
    }


def compile_representative(
    q: torch.Tensor,
    saved: torch.Tensor,
    triangular: torch.Tensor,
    precision_mode: int,
):
    args = panel_arguments(q, saved, triangular, 0)
    return _compact_wy_precision_kernel.warmup(
        *args,
        grid=(q.shape[0], triton.cdiv(q.shape[-1], 64)),
        **launch_options(precision_mode),
    )


@torch.no_grad()
def replay(
    vectors: torch.Tensor,
    saved: torch.Tensor,
    precision_mode: int,
) -> torch.Tensor:
    batch, n, _ = vectors.shape
    triangular = form_triangular(saved)
    output = vectors.clone()
    panel_total = (n - 2 + 31) // 32
    for panel_id in range(panel_total - 1, -1, -1):
        args = panel_arguments(output, saved, triangular, panel_id)
        _compact_wy_precision_kernel[(batch, triton.cdiv(n, 64))](
            *args, **launch_options(precision_mode)
        )
    return output


def orthogonality_metrics(output: torch.Tensor) -> dict:
    batch, n, _ = output.shape
    q = output.double()
    gram = q.mT @ q
    eye = torch.eye(n, device=output.device, dtype=torch.float64).expand(
        batch, -1, -1
    )
    residual = torch.linalg.matrix_norm(
        gram - eye, ord=1, dim=(-2, -1)
    )
    scaled = residual / (torch.finfo(torch.float32).eps * n)
    return {
        "orthogonality_residual_max": float(residual.amax()),
        "orthogonality_scaled_max": float(scaled.amax()),
        "orthogonality_scaled_median": float(scaled.median()),
    }


@contextmanager
def patched_precisions(precision_by_n: dict[int, int]):
    original = sub._tensor_wy_backtransform_saved_

    def replacement(vectors: torch.Tensor, saved: torch.Tensor):
        mode = precision_by_n.get(vectors.shape[-1])
        if mode is None:
            return original(vectors, saved)
        return replay(vectors, saved, mode)

    sub._tensor_wy_backtransform_saved_ = replacement
    try:
        yield
    finally:
        sub._tensor_wy_backtransform_saved_ = original


def run_parent(data: torch.Tensor, precision_by_n: dict[int, int] | None):
    if precision_by_n is None:
        return sub.custom_kernel(data)
    with patched_precisions(precision_by_n):
        return sub.custom_kernel(data)


@torch.no_grad()
def paired_parent(
    data: torch.Tensor,
    precision_by_n: dict[int, int],
    pairs: int,
) -> dict:
    for config in (None, precision_by_n, precision_by_n, None):
        output = run_parent(data, config)
        del output
    torch.cuda.synchronize()
    samples = {"production": [], "candidate": []}
    for pair in range(pairs):
        order = (
            (("production", None), ("candidate", precision_by_n))
            if pair % 2 == 0
            else (("candidate", precision_by_n), ("production", None))
        )
        for name, config in order:
            clear_l2_cache()
            begin = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            begin.record()
            output = run_parent(data, config)
            end.record()
            end.synchronize()
            samples[name].append(begin.elapsed_time(end))
            del output
    output = run_parent(data, precision_by_n)
    torch.cuda.synchronize()
    good, message = check_implementation(data, output)
    production = statistics.median(samples["production"])
    candidate = statistics.median(samples["candidate"])
    return {
        "production_median_ms": production,
        "candidate_median_ms": candidate,
        "speedup": production / candidate,
        "samples_ms": samples,
        "check": bool(good),
        "check_message": message,
    }


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--parent-pairs", type=int, default=5)
    parser.add_argument("--force-n256-gate", action="store_true")
    parser.add_argument("--json-out", type=Path)
    args = parser.parse_args()

    torch.cuda.set_device(0)
    started = time.time()
    mixed = generate_input(
        640, 512, 2, benchmark_input_seed(770001), "mixed"
    )
    capture_output, captures = capture_replays(mixed)
    capture_good, capture_message = check_implementation(
        mixed, capture_output
    )
    selected = {}
    for capture in captures:
        n = int(capture["shape"][-1])
        if n in (256, 320) and (
            n not in selected
            or capture["shape"][0] > selected[n]["shape"][0]
        ):
            selected[n] = capture
    if set(selected) != {256, 320}:
        raise RuntimeError(f"expected n256/n320 captures, got {selected.keys()}")

    scans = {}
    promoted = {}
    for n in (256, 320):
        raw = selected[n]["vectors"]
        saved = selected[n]["saved"]
        reference = sub._tensor_wy_backtransform_saved_(
            raw.clone(), saved
        )
        production = timed(
            lambda raw=raw, saved=saved: sub._tensor_wy_backtransform_saved_(
                raw.clone(), saved
            ),
            args.repeats,
        )
        triangular = form_triangular(saved)
        modes = {}
        for mode, name in PRECISIONS.items():
            compiled = compile_representative(
                raw.clone(), saved, triangular, mode
            )
            timing = timed(
                lambda mode=mode, raw=raw, saved=saved: replay(
                    raw, saved, mode
                ),
                args.repeats,
            )
            paired_timing = paired_isolated(
                lambda raw=raw, saved=saved: sub._tensor_wy_backtransform_saved_(
                    raw.clone(), saved
                ),
                lambda mode=mode, raw=raw, saved=saved: replay(
                    raw, saved, mode
                ),
                args.repeats,
            )
            output = replay(raw, saved, mode)
            torch.cuda.synchronize()
            difference = (output - reference).abs()
            modes[name] = {
                "precision_mode": mode,
                "timing": timing,
                "speedup": paired_timing["speedup"],
                "paired": paired_timing,
                "max_abs_difference": float(difference.amax()),
                "mean_abs_difference": float(difference.mean()),
                "finite": bool(torch.isfinite(output).all()),
                "orthogonality": orthogonality_metrics(output),
                "resources": resource_audit(compiled),
            }
        ieee_orthogonality = modes["ieee"]["orthogonality"][
            "orthogonality_residual_max"
        ]
        for row in modes.values():
            row["orthogonality_ratio_vs_ieee"] = (
                row["orthogonality"]["orthogonality_residual_max"]
                / max(ieee_orthogonality, 1.0e-30)
            )
        eligible = [
            (name, row)
            for name, row in modes.items()
            if name != "ieee"
            and row["finite"]
            and row["speedup"] >= 1.10
            and row["max_abs_difference"] <= 5.0e-4
            and row["orthogonality_ratio_vs_ieee"] <= 1.02
        ]
        eligible.sort(key=lambda item: item[1]["speedup"], reverse=True)
        if eligible:
            promoted[n] = eligible[0][1]["precision_mode"]
        scans[str(n)] = {
            "shape": selected[n]["shape"],
            "production": production,
            "modes": modes,
            "winner": eligible[0][0] if eligible else None,
        }

    if args.force_n256_gate:
        promoted = {256: 1}

    parents = {}
    if promoted:
        all_cases = (
            ("dense1024", 60, 1024, 2, 75342, "dense"),
            ("nearrank1024", 60, 1024, 0, 770005, "nearrank"),
            ("rankdef512", 640, 512, 0, 770003, "rankdef"),
            (
                "lapack512",
                640,
                512,
                0,
                780001,
                "lapack_dense_even_spectrum",
            ),
        )
        cases = all_cases[:1] if args.force_n256_gate else all_cases
        for label, batch, n, cond, seed, case in cases:
            data = generate_input(
                batch, n, cond, benchmark_input_seed(seed), case
            )
            parents[label] = paired_parent(
                data, promoted, args.parent_pairs
            )

    result = {
        "device": torch.cuda.get_device_name(0),
        "triton_version": triton.__version__,
        "bf16x6_supported": False,
        "bf16x6_reason": (
            "Triton 3.7.1 tl.dot NVIDIA input_precision supports only "
            "ieee, tf32x3, and tf32"
        ),
        "capture_parent_check": {
            "check": bool(capture_good),
            "message": capture_message,
        },
        "capture_shapes": [capture["shape"] for capture in captures],
        "scans": scans,
        "promoted_precision_by_n": {
            str(n): PRECISIONS[mode] for n, mode in promoted.items()
        },
        "forced_n256_gate": bool(args.force_n256_gate),
        "parents": parents,
        "wall_seconds": time.time() - started,
    }
    print(json.dumps(result), flush=True)
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
