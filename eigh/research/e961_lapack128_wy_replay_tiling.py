"""E961: route-local compact-WY replay tiling for LAPACK n128 leaves.

The global replay helper uses four factor warps and 64 output columns per
consumer program.  The LAPACK-even route always replays four panels over a
large batch of n128 leaves.  Earlier isolated work indicated that two factor
warps plus 128 output columns can reduce launch and duplicated panel traffic.
Keep the experiment route-local so dense/rankdef paths cannot regress.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
from pathlib import Path
import statistics

import torch
import triton

import submission as sub
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
EXPECTED_HASH = "d2e961ff0b91527afcfe7d6b2b01b3e4a03d5f164af65cb1133f168e351efbfc"
OUTPUT = ROOT / "results/e961_lapack128_wy_replay_tiling_d2e961ff.json"
ORIGINAL = sub._e196_lapack_n128_leaf_eigh


def source_hash() -> str:
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


@torch.no_grad()
def replay(
    vectors: torch.Tensor,
    saved: torch.Tensor,
    factor_warps: int,
    block_cols: int,
    consumer_warps: int,
) -> torch.Tensor:
    batch, n, _ = vectors.shape
    panel_width = 32
    panel_total = 4
    triangular = torch.empty(
        (batch, panel_total, panel_width, panel_width),
        device=vectors.device,
        dtype=vectors.dtype,
    )
    sub._householder_compact_t16_kernel[(batch, panel_total)](
        saved,
        triangular,
        n,
        panel_total,
        panel_width=panel_width,
        block_rows=32,
        num_warps=factor_warps,
        num_stages=2,
    )
    for panel_id in range(panel_total - 1, -1, -1):
        panel_start = panel_id * panel_width
        panel_count = min(panel_width, n - 2 - panel_start)
        active_start = panel_start + 1
        panel_rows = n - active_start
        sub._compact_wy_backtransform_kernel[
            (batch, triton.cdiv(n, block_cols))
        ](
            vectors,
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
            panel_width=panel_width,
            masked_support=True,
            projection_stages=1,
            block_rows=32,
            block_cols=block_cols,
            use_tf32=False,
            num_warps=consumer_warps,
            num_stages=1,
        )
    return vectors


@torch.no_grad()
def candidate_leaf(data: torch.Tensor):
    batch = data.shape[0]
    vectors = torch.empty_like(data)
    values = torch.empty(data.shape[:-1], device=data.device, dtype=torch.float32)
    saved = torch.empty_like(data)
    diagonal = torch.empty_like(values)
    off_diagonal = torch.empty_like(values)
    timers = torch.empty((batch, 5), device=data.device, dtype=torch.int64)
    sub._e196_lapack_n128_reduce_kernel().launch(
        (batch, 1, 1),
        (256, 1, 1),
        (data, saved, diagonal, off_diagonal, timers),
        shared_mem=sub._E196_N128_REDUCE_SHARED_BYTES,
    )
    sub._e196_lapack_n128_solve_kernel().launch(
        (batch, 1, 1),
        (256, 1, 1),
        (diagonal, off_diagonal, vectors, values, timers),
        shared_mem=sub._N128_SHARED_BYTES,
    )
    return replay(vectors, saved, 2, 128, 4), values


@contextlib.contextmanager
def patched(enabled: bool):
    sub._e196_lapack_n128_leaf_eigh = candidate_leaf if enabled else ORIGINAL
    try:
        yield
    finally:
        sub._e196_lapack_n128_leaf_eigh = ORIGINAL


def matrix_for(rotation=None):
    declared = 780001 if rotation is None else _combine(780001, rotation)
    return generate_input(
        640,
        512,
        0,
        benchmark_input_seed(declared),
        "lapack_dense_even_spectrum",
    )


@torch.no_grad()
def parent(matrix: torch.Tensor, enabled: bool):
    with patched(enabled):
        return sub.custom_kernel(matrix)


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


def paired(matrix, pairs=40):
    base = lambda: parent(matrix, False)
    candidate = lambda: parent(matrix, True)
    base(); candidate(); candidate(); base(); torch.cuda.synchronize()
    old_samples, new_samples, savings = [], [], []
    for index in range(pairs):
        if index & 1:
            new = elapsed(candidate); old = elapsed(base)
        else:
            old = elapsed(base); new = elapsed(candidate)
        old_samples.append(old)
        new_samples.append(new)
        savings.append(old - new)
    return {
        "base_median_ms": statistics.median(old_samples),
        "candidate_median_ms": statistics.median(new_samples),
        "paired_saving_median_ms": statistics.median(savings),
        "wins": sum(value > 0.0 for value in savings),
        "pairs": pairs,
        "base_samples_ms": old_samples,
        "candidate_samples_ms": new_samples,
        "paired_savings_ms": savings,
    }


@torch.no_grad()
def main():
    observed = source_hash()
    if observed != EXPECTED_HASH:
        raise RuntimeError(f"source drift: {observed}")
    matrix = matrix_for()
    baseline = parent(matrix, False)
    output = parent(matrix, True)
    checker = list(check_implementation(matrix, output))
    equivalence = {
        "q_max_abs": float((baseline[0] - output[0]).abs().amax()),
        "l_max_abs": float((baseline[1] - output[1]).abs().amax()),
    }
    timing = paired(matrix) if checker[0] else None
    rotations = []
    if timing is not None and timing["paired_saving_median_ms"] >= 0.10:
        for rotation in (17, 5907, 99173, 20260703, 3, 42, 123, 1729):
            local = matrix_for(rotation)
            local_checker = list(
                check_implementation(local, parent(local, True))
            )
            rotations.append({"rotation": rotation, "checker": local_checker})
            if not local_checker[0]:
                break
    decision = (
        "PROMOTE"
        if checker[0]
        and timing is not None
        and timing["paired_saving_median_ms"] >= 0.10
        and timing["wins"] >= 30
        and len(rotations) == 8
        and all(item["checker"][0] for item in rotations)
        else "NO_GO"
    )
    result = {
        "experiment": "E961 LAPACK n128 route-local WY replay tiling",
        "submission_sha256": observed,
        "checker": checker,
        "equivalence": equivalence,
        "timing": timing,
        "rotations": rotations,
        "decision": decision,
        "submission_sha256_at_finish": source_hash(),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
