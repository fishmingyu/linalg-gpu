"""Persistent compact-WY replay experiments (research only).

The production implementation launches one Triton program per
``matrix x Q-column-tile x panel``.  This file tests two single-launch
alternatives for the packed-reflector replay used by
``_tensor_wy_backtransform_saved_``:

* ``streamed`` keeps the production 32-row projection loop, but moves the
  reverse panel loop inside one Triton program.  Q still visits global memory
  once per panel; this isolates launch overhead.
* ``resident`` loads one complete Q column tile into the program, applies all
  panels to that live tile, and stores it once.  This is the intended
  persistent dataflow, at the cost of considerably higher register pressure.

No production source is modified.  Parent A/B tests monkey-patch the Python
symbol only for the duration of the test.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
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
def _e401_compact_wy_streamed_kernel(
    q,
    saved,
    triangular,
    n: tl.constexpr,
    panel_total: tl.constexpr,
    panel_width: tl.constexpr,
    block_rows: tl.constexpr,
    block_cols: tl.constexpr,
    use_tf32x3: tl.constexpr,
):
    """One launch per matrix/column tile, with global Q between panels."""
    batch = tl.program_id(0)
    tile_col = tl.program_id(1)
    rank = tl.arange(0, panel_width)
    cols = tile_col * block_cols + tl.arange(0, block_cols)
    column_mask = cols < n

    # A runtime loop avoids cloning the large dot-product IR panel_total times.
    for reverse_id in tl.range(0, panel_total):
        panel_id = panel_total - 1 - reverse_id
        panel_start = panel_id * panel_width
        panel_count = tl.minimum(panel_width, n - 2 - panel_start)
        active_start = panel_start + 1
        panel_rows = n - active_start
        projection = tl.zeros((panel_width, block_cols), tl.float32)
        for current in tl.range(0, n, block_rows, num_stages=1):
            local_rows = current + tl.arange(0, block_rows)
            rows = active_start + local_rows
            panel_mask = (
                (local_rows[None, :] < panel_rows)
                & (rank[:, None] < panel_count)
                & (local_rows[None, :] >= rank[:, None])
            )
            v_transpose = tl.load(
                saved + batch * n * n + panel_start * n + active_start
                + local_rows[None, :] + rank[:, None] * n,
                mask=panel_mask,
                other=0.0,
            )
            q_tile = tl.load(
                q + batch * n * n + rows[:, None] * n + cols[None, :],
                mask=(local_rows[:, None] < panel_rows)
                & column_mask[None, :],
                other=0.0,
            )
            if use_tf32x3:
                projection += tl.dot(
                    v_transpose, q_tile, input_precision="tf32x3"
                )
            else:
                projection += tl.dot(
                    v_transpose, q_tile, input_precision="ieee"
                )

        triangular_transpose = tl.load(
            triangular
            + batch * panel_total * panel_width * panel_width
            + panel_id * panel_width * panel_width
            + rank[None, :] * panel_width
            + rank[:, None]
        )
        if use_tf32x3:
            transformed = tl.dot(
                triangular_transpose, projection,
                input_precision="tf32x3",
            )
        else:
            transformed = tl.dot(
                triangular_transpose, projection, input_precision="ieee"
            )
        for current in tl.range(0, n, block_rows):
            local_rows = current + tl.arange(0, block_rows)
            rows = active_start + local_rows
            panel_mask = (
                (local_rows[:, None] < panel_rows)
                & (rank[None, :] < panel_count)
                & (local_rows[:, None] >= rank[None, :])
            )
            v = tl.load(
                saved + batch * n * n + panel_start * n + active_start
                + local_rows[:, None] + rank[None, :] * n,
                mask=panel_mask,
                other=0.0,
            )
            q_tile = tl.load(
                q + batch * n * n + rows[:, None] * n + cols[None, :],
                mask=(local_rows[:, None] < panel_rows)
                & column_mask[None, :],
                other=0.0,
            )
            if use_tf32x3:
                q_tile -= tl.dot(
                    v, transformed, input_precision="tf32x3"
                )
            else:
                q_tile -= tl.dot(v, transformed, input_precision="ieee")
            tl.store(
                q + batch * n * n + rows[:, None] * n + cols[None, :],
                q_tile,
                mask=(local_rows[:, None] < panel_rows)
                & column_mask[None, :],
            )


@triton.jit
def _e401_compact_wy_resident_kernel(
    q,
    saved,
    triangular,
    n: tl.constexpr,
    panel_total: tl.constexpr,
    panel_width: tl.constexpr,
    resident_rows: tl.constexpr,
    block_cols: tl.constexpr,
    use_tf32x3: tl.constexpr,
):
    """Keep a padded full-height Q column tile live across every panel."""
    batch = tl.program_id(0)
    tile_col = tl.program_id(1)
    rows = tl.arange(0, resident_rows)
    cols = tile_col * block_cols + tl.arange(0, block_cols)
    rank = tl.arange(0, panel_width)
    q_mask = (rows[:, None] < n) & (cols[None, :] < n)
    q_tile = tl.load(
        q + batch * n * n + rows[:, None] * n + cols[None, :],
        mask=q_mask,
        other=0.0,
    )

    for reverse_id in tl.range(0, panel_total):
        panel_id = panel_total - 1 - reverse_id
        panel_start = panel_id * panel_width
        panel_count = tl.minimum(panel_width, n - 2 - panel_start)
        active_start = panel_start + 1
        local_rows = rows - active_start
        v_mask = (
            (rows[:, None] < n)
            & (local_rows[:, None] >= rank[None, :])
            & (rank[None, :] < panel_count)
        )
        v = tl.load(
            saved + batch * n * n + panel_start * n + rows[:, None]
            + rank[None, :] * n,
            mask=v_mask,
            other=0.0,
        )
        if use_tf32x3:
            projection = tl.dot(
                tl.trans(v), q_tile, input_precision="tf32x3"
            )
        else:
            projection = tl.dot(
                tl.trans(v), q_tile, input_precision="ieee"
            )
        triangular_transpose = tl.load(
            triangular
            + batch * panel_total * panel_width * panel_width
            + panel_id * panel_width * panel_width
            + rank[None, :] * panel_width
            + rank[:, None]
        )
        if use_tf32x3:
            transformed = tl.dot(
                triangular_transpose, projection,
                input_precision="tf32x3",
            )
            q_tile -= tl.dot(v, transformed, input_precision="tf32x3")
        else:
            transformed = tl.dot(
                triangular_transpose, projection,
                input_precision="ieee",
            )
            q_tile -= tl.dot(v, transformed, input_precision="ieee")

    tl.store(q + batch * n * n + rows[:, None] * n + cols[None, :], q_tile,
             mask=q_mask)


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
def replay_streamed_config(
    vectors: torch.Tensor,
    saved: torch.Tensor,
    *,
    block_cols: int = 64,
    num_warps: int = 4,
    use_tf32x3: bool = False,
) -> torch.Tensor:
    batch, n, _ = vectors.shape
    panel_width = 32
    panel_total = (n - 2 + panel_width - 1) // panel_width
    triangular = _form_triangular(saved)
    _e401_compact_wy_streamed_kernel[(batch, triton.cdiv(n, block_cols))](
        vectors,
        saved,
        triangular,
        n,
        panel_total,
        panel_width=panel_width,
        block_rows=32,
        block_cols=block_cols,
        use_tf32x3=use_tf32x3,
        num_warps=num_warps,
        num_stages=1,
    )
    return vectors


@torch.no_grad()
def replay_streamed(vectors: torch.Tensor, saved: torch.Tensor) -> torch.Tensor:
    return replay_streamed_config(vectors, saved)


@torch.no_grad()
def replay_resident_config(
    vectors: torch.Tensor,
    saved: torch.Tensor,
    *,
    block_cols: int = 16,
    num_warps: int = 8,
    use_tf32x3: bool = False,
) -> torch.Tensor:
    batch, n, _ = vectors.shape
    panel_width = 32
    panel_total = (n - 2 + panel_width - 1) // panel_width
    triangular = _form_triangular(saved)
    resident_rows = triton.next_power_of_2(n)
    _e401_compact_wy_resident_kernel[(batch, triton.cdiv(n, block_cols))](
        vectors,
        saved,
        triangular,
        n,
        panel_total,
        panel_width=panel_width,
        resident_rows=resident_rows,
        block_cols=block_cols,
        use_tf32x3=use_tf32x3,
        num_warps=num_warps,
        num_stages=1,
    )
    return vectors


@torch.no_grad()
def replay_resident(vectors: torch.Tensor, saved: torch.Tensor) -> torch.Tensor:
    return replay_resident_config(vectors, saved)


def timed(
    function: Callable[[], Any], *, repeats: int = 7, warmup: int = 2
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


def capture_saved_replays(data: torch.Tensor) -> tuple[Any, list[dict[str, Any]]]:
    """Run one parent and retain raw input to each packed replay call."""
    original = sub._tensor_wy_backtransform_saved_
    captures: list[dict[str, Any]] = []

    def wrapper(vectors: torch.Tensor, saved: torch.Tensor) -> torch.Tensor:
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


def isolated_results(
    captures: list[dict[str, Any]], repeats: int
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for call_id, captured in enumerate(captures):
        raw = captured["vectors"]
        saved = captured["saved"]
        reference = sub._tensor_wy_backtransform_saved_(raw.clone(), saved)
        torch.cuda.synchronize()
        row: dict[str, Any] = {
            "call": call_id,
            "shape": captured["shape"],
        }
        baseline_ms, baseline_samples, _ = timed(
            lambda: sub._tensor_wy_backtransform_saved_(raw.clone(), saved),
            repeats=repeats,
        )
        row["baseline_ms"] = baseline_ms
        row["baseline_samples_ms"] = baseline_samples
        for label, candidate in (
            ("streamed", replay_streamed),
            ("resident", replay_resident),
        ):
            started = time.monotonic()
            try:
                candidate_output = candidate(raw.clone(), saved)
                torch.cuda.synchronize()
                compile_seconds = time.monotonic() - started
                difference = (candidate_output - reference).abs()
                candidate_ms, candidate_samples, _ = timed(
                    lambda fn=candidate: fn(raw.clone(), saved),
                    repeats=repeats,
                )
                row[f"{label}_status"] = "ok"
                row[f"{label}_compile_seconds"] = compile_seconds
                row[f"{label}_ms"] = candidate_ms
                row[f"{label}_samples_ms"] = candidate_samples
                row[f"{label}_speedup"] = baseline_ms / candidate_ms
                row[f"{label}_amax_diff"] = difference.amax().item()
                row[f"{label}_mean_diff"] = difference.mean().item()
            except Exception as error:  # compile/resource failure is a result
                row[f"{label}_status"] = "error"
                row[f"{label}_error"] = repr(error)
        rows.append(row)
    return rows


def parent_ab(
    data: torch.Tensor,
    candidate: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    repeats: int,
) -> dict[str, Any]:
    original = sub._tensor_wy_backtransform_saved_
    def run(use_candidate: bool):
        sub._tensor_wy_backtransform_saved_ = (
            candidate if use_candidate else original
        )
        try:
            return sub.custom_kernel(data)
        finally:
            sub._tensor_wy_backtransform_saved_ = original

    # Paired A/B/A/B prevents the long parent from turning normal clock/cache
    # drift into a fictitious replay speedup.
    for _ in range(3):
        run(False)
        run(True)
    torch.cuda.synchronize()
    baseline_samples: list[float] = []
    candidate_samples: list[float] = []
    baseline_output = None
    candidate_output = None
    for repeat in range(repeats):
        order = (False, True) if repeat % 2 == 0 else (True, False)
        for use_candidate in order:
            clear_l2_cache()
            begin = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            begin.record()
            output = run(use_candidate)
            end.record()
            end.synchronize()
            sample = begin.elapsed_time(end)
            if use_candidate:
                candidate_samples.append(sample)
                candidate_output = output
            else:
                baseline_samples.append(sample)
                baseline_output = output
    baseline_ms = statistics.median(baseline_samples)
    candidate_ms = statistics.median(candidate_samples)
    difference = (candidate_output[0] - baseline_output[0]).abs()
    return {
        "baseline_ms": baseline_ms,
        "baseline_samples_ms": baseline_samples,
        "candidate_ms": candidate_ms,
        "candidate_samples_ms": candidate_samples,
        "speedup": baseline_ms / candidate_ms,
        "q_amax_diff": difference.amax().item(),
        "q_mean_diff": difference.mean().item(),
        "checker": check_implementation(data, candidate_output),
    }


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument(
        "--json-out", type=Path,
        default=Path("results/e401_compact_wy_persistent.json"),
    )
    parser.add_argument(
        "--skip-parent", action="store_true",
        help="Only capture and time isolated replay calls.",
    )
    args = parser.parse_args()

    cases = {
        "dense512": (640, 512, 1, 1029, "dense"),
        "mixed512": (640, 512, 2, 770001, "mixed"),
    }
    result: dict[str, Any] = {
        "device": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "triton": triton.__version__,
        "cases": {},
    }
    for label, (batch, n, cond, declared_seed, case) in cases.items():
        actual_seed = benchmark_input_seed(declared_seed)
        print(f"capture {label} actual_seed={actual_seed}", flush=True)
        data = generate_input(batch, n, cond, actual_seed, case)
        baseline_output, captures = capture_saved_replays(data)
        check = check_implementation(data, baseline_output)
        print(
            f"{label}: checker={check} replay_shapes="
            f"{[entry['shape'] for entry in captures]}",
            flush=True,
        )
        case_result: dict[str, Any] = {
            "declared_seed": declared_seed,
            "actual_seed": actual_seed,
            "baseline_checker": check,
            "isolated": isolated_results(captures, args.repeats),
        }
        for row in case_result["isolated"]:
            print(json.dumps(row), flush=True)

        if not args.skip_parent:
            for candidate_label, candidate in (
                ("streamed", replay_streamed),
                ("resident", replay_resident),
            ):
                if all(
                    row.get(f"{candidate_label}_status") == "ok"
                    for row in case_result["isolated"]
                ):
                    try:
                        case_result[f"parent_{candidate_label}"] = parent_ab(
                            data, candidate, args.repeats
                        )
                    except Exception as error:
                        case_result[f"parent_{candidate_label}"] = {
                            "error": repr(error)
                        }
                    print(
                        f"{label} parent {candidate_label}: "
                        f"{case_result[f'parent_{candidate_label}']}",
                        flush=True,
                    )
        result["cases"][label] = case_result
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(result, indent=2) + "\n")
        del data, baseline_output, captures
        torch.cuda.empty_cache()

    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
