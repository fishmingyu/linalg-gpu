"""TF32x3 dense-panel replay screen for E549 exact1024."""

from __future__ import annotations

import contextlib
import hashlib
import json
from pathlib import Path
import statistics

import torch
import triton
import triton.language as tl

import submission as sub
from reference import check_implementation
from research import e655_e549_tf32_panel_polish as base
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
EXPECTED_HASH = "f00baf90c513f060726f1beccf3ff978bf0deda1938eedc49cc0c03dc018eba9"
ORIGINAL_BACK = sub.dense_panel_backtransform


@triton.jit
def KERNEL(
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
    use_tf32: tl.constexpr,
):
    batch = tl.program_id(0)
    tile_col = tl.program_id(1)
    rank = tl.arange(0, panel_width)
    cols = tile_col * block_cols + tl.arange(0, block_cols)
    column_mask = cols < n
    projection = tl.zeros((panel_width, block_cols), tl.float32)
    for current in tl.range(
        0, panel_rows, block_rows, num_stages=projection_stages
    ):
        local_rows = current + tl.arange(0, block_rows)
        rows = active_start + local_rows
        panel_mask = (
            (local_rows[None, :] < panel_rows)
            & (rank[:, None] < panel_count)
        )
        if masked_support:
            panel_mask &= local_rows[None, :] >= support_start + rank[:, None]
        v_transpose = tl.load(
            panel + batch * panel_batch_stride + panel_offset
            + local_rows[None, :] + rank[:, None] * panel_column_stride,
            mask=panel_mask,
            other=0.0,
        )
        q_tile = tl.load(
            q + batch * n * n + rows[:, None] * n + cols[None, :],
            mask=(local_rows[:, None] < panel_rows) & column_mask[None, :],
            other=0.0,
        )
        projection += tl.dot(
            v_transpose, q_tile, input_precision="tf32x3"
        )
    triangular_transpose = tl.load(
        triangular + batch * triangular_batch_stride + triangular_offset
        + rank[None, :] * panel_width + rank[:, None]
    )
    transformed = tl.dot(
        triangular_transpose, projection, input_precision="tf32x3"
    )
    for current in tl.range(0, panel_rows, block_rows):
        local_rows = current + tl.arange(0, block_rows)
        rows = active_start + local_rows
        panel_mask = (
            (local_rows[:, None] < panel_rows)
            & (rank[None, :] < panel_count)
        )
        if masked_support:
            panel_mask &= local_rows[:, None] >= support_start + rank[None, :]
        v = tl.load(
            panel + batch * panel_batch_stride + panel_offset
            + local_rows[:, None] + rank[None, :] * panel_column_stride,
            mask=panel_mask,
            other=0.0,
        )
        q_tile = tl.load(
            q + batch * n * n + rows[:, None] * n + cols[None, :],
            mask=(local_rows[:, None] < panel_rows) & column_mask[None, :],
            other=0.0,
        )
        q_tile -= tl.dot(v, transformed, input_precision="tf32x3")
        tl.store(
            q + batch * n * n + rows[:, None] * n + cols[None, :],
            q_tile,
            mask=(local_rows[:, None] < panel_rows) & column_mask[None, :],
        )


def source_hash():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


@torch.no_grad()
def backtransform(q, panels, *, precision="highest", polar_steps=0):
    n = q.shape[-1]
    for active_start, panel, triangular in reversed(panels):
        panel_rows = n - active_start
        KERNEL[(q.shape[0], triton.cdiv(n, 32))](
            q,
            panel,
            triangular,
            n,
            active_start,
            panel_rows,
            panel_rows * 32,
            0,
            panel_rows,
            32,
            0,
            32 * 32,
            0,
            panel_width=32,
            masked_support=False,
            projection_stages=2,
            block_rows=32,
            block_cols=32,
            use_tf32=True,
            num_warps=4,
            num_stages=2,
        )
    if polar_steps:
        previous = torch.get_float32_matmul_precision()
        torch.set_float32_matmul_precision("high")
        try:
            for _ in range(polar_steps):
                gram = q.mT @ q
                gram.mul_(-0.5)
                gram.diagonal(dim1=-2, dim2=-1).add_(1.5)
                q = q @ gram
        finally:
            torch.set_float32_matmul_precision(previous)
    return q


@contextlib.contextmanager
def variant(steps):
    if steps is None:
        sub.dense_panel_backtransform = ORIGINAL_BACK
    else:
        sub.dense_panel_backtransform = (
            lambda q, panels, precision="highest": backtransform(
                q, panels, precision=precision, polar_steps=steps
            )
        )
    try:
        yield
    finally:
        sub.dense_panel_backtransform = ORIGINAL_BACK


@torch.no_grad()
def parent(matrix, steps):
    with variant(steps):
        return sub.custom_kernel(matrix)


@torch.no_grad()
def stage(matrix, steps):
    with variant(steps):
        return sub._e549_owned_exact1024(matrix)


def elapsed(function):
    clear_l2_cache()
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    begin.record()
    output = function()
    end.record()
    end.synchronize()
    value = float(begin.elapsed_time(end))
    del output
    return value


def timed(function, repeats=12):
    for _ in range(2):
        function()
    torch.cuda.synchronize()
    samples = [elapsed(function) for _ in range(repeats)]
    return {"median_ms": statistics.median(samples), "samples_ms": samples}


def paired(functions, pairs):
    for function in functions.values():
        function()
    torch.cuda.synchronize()
    samples = {name: [] for name in functions}
    savings = []
    for index in range(pairs):
        order = tuple(functions) if index % 2 == 0 else tuple(reversed(functions))
        row = {}
        for name in order:
            row[name] = elapsed(functions[name])
            samples[name].append(row[name])
        savings.append(row["production"] - row["candidate"])
    return {
        "median_ms": {
            name: statistics.median(values) for name, values in samples.items()
        },
        "paired_saving_ms": statistics.median(savings),
        "wins": sum(value > 0 for value in savings),
        "pairs": pairs,
        "samples_ms": samples,
    }


@torch.no_grad()
def main():
    if source_hash() != EXPECTED_HASH:
        raise RuntimeError(f"source drift: {source_hash()}")
    actual = base.matrix_for()
    exact = base.exact_group(actual)
    screens = {}
    best = None
    for steps in (0, 1, 2):
        output = stage(exact, steps)
        checker = check_implementation(exact, output)
        timing = timed(lambda steps=steps: stage(exact, steps))
        screens[str(steps)] = {"checker": checker, "timing": timing}
        print(steps, checker, timing, flush=True)
        if checker[0] and (
            best is None
            or timing["median_ms"] < screens[str(best)]["timing"]["median_ms"]
        ):
            best = steps
    seeds = (17, 5907, 99173, 20260703, 65535, 65536, 65537)
    checks = []
    if best is not None:
        for seed in seeds:
            matrix = base.matrix_for(seed)
            output = parent(matrix, best)
            checker = check_implementation(matrix, output)
            checks.append({"seed": seed, "checker": checker})
            print(seed, checker, flush=True)
            if not checker[0]:
                break
    all_pass = len(checks) == len(seeds) and all(
        row["checker"][0] for row in checks
    )
    timing = None
    if all_pass:
        timing = paired(
            {
                "production": lambda: parent(actual, None),
                "candidate": lambda: parent(actual, best),
            },
            32,
        )
    result = {
        "experiment": "E657 E549 TF32x3 panel replay",
        "source_hash": EXPECTED_HASH,
        "screens": screens,
        "best_steps": best,
        "checks": checks,
        "all_pass": all_pass,
        "parent32": timing,
        "promote": bool(
            all_pass
            and timing is not None
            and timing["paired_saving_ms"] > 0.2
            and timing["wins"] >= 24
        ),
        "source_hash_after": source_hash(),
    }
    (ROOT / "results/e657_e549_tf32x3_panel.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )
    print(json.dumps({
        "best": best,
        "parent32": timing,
        "promote": result["promote"],
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
