"""Exact mixed1024 parent profile and grouped default-queue DAG screen.

Research-only: this module monkeypatches the partition entry point while it is
running and never edits ``submission.py``.  All GPU work stays on PyTorch's
default CUDA queue.  The grouped candidate uses one permutation pack, the
unchanged three solvers, and two Triton output scatters (ordinary layout and
the transposed storage returned by XsyevBatched).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable

import torch
import triton
import triton.language as tl

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.e291_mixed1024_rowscale_partition import rowscale1024
from research.e306_clustered1024_purified import clustered1024
from utils import clear_l2_cache


DECLARED_SEED = 770002
ACTUAL_SEED = benchmark_input_seed(DECLARED_SEED)


@triton.jit
def _scatter_ordinary_grouped(
    dense_q,
    dense_l,
    repeated_q,
    repeated_l,
    permutation,
    output_q,
    output_l,
    dense_count: tl.constexpr,
    ordinary_count: tl.constexpr,
    N: tl.constexpr,
    BLOCK: tl.constexpr,
):
    grouped_matrix = tl.program_id(0)
    tile = tl.program_id(1)
    offsets = tile * BLOCK + tl.arange(0, BLOCK)
    matrix_elements = N * N
    mask = offsets < matrix_elements
    original_matrix = tl.load(permutation + grouped_matrix).to(tl.int64)
    dense = grouped_matrix < dense_count
    local_matrix = tl.where(
        dense, grouped_matrix, grouped_matrix - dense_count
    ).to(tl.int64)
    dense_values = tl.load(
        dense_q + local_matrix * matrix_elements + offsets,
        mask=mask & dense,
        other=0.0,
    )
    repeated_values = tl.load(
        repeated_q + local_matrix * matrix_elements + offsets,
        mask=mask & ~dense,
        other=0.0,
    )
    values = tl.where(dense, dense_values, repeated_values)
    tl.store(
        output_q + original_matrix * matrix_elements + offsets,
        values,
        mask=mask,
    )
    eigen_mask = offsets < N
    dense_eigenvalues = tl.load(
        dense_l + local_matrix * N + offsets,
        mask=eigen_mask & dense,
        other=0.0,
    )
    repeated_eigenvalues = tl.load(
        repeated_l + local_matrix * N + offsets,
        mask=eigen_mask & ~dense,
        other=0.0,
    )
    tl.store(
        output_l + original_matrix * N + offsets,
        tl.where(dense, dense_eigenvalues, repeated_eigenvalues),
        mask=eigen_mask,
    )


@triton.jit
def _scatter_four_ordinary_grouped(
    q0,
    l0,
    q1,
    l1,
    q2,
    l2,
    q3,
    l3,
    permutation,
    output_q,
    output_l,
    count0: tl.constexpr,
    count1: tl.constexpr,
    count2: tl.constexpr,
    ordinary_count: tl.constexpr,
    N: tl.constexpr,
    BLOCK: tl.constexpr,
):
    grouped_matrix = tl.program_id(0)
    tile = tl.program_id(1)
    offsets = tile * BLOCK + tl.arange(0, BLOCK)
    matrix_elements = N * N
    mask = offsets < matrix_elements
    boundary1 = count0 + count1
    boundary2 = boundary1 + count2
    group0 = grouped_matrix < count0
    group1 = (grouped_matrix >= count0) & (grouped_matrix < boundary1)
    group2 = (grouped_matrix >= boundary1) & (grouped_matrix < boundary2)
    group3 = grouped_matrix >= boundary2
    local0 = grouped_matrix
    local1 = grouped_matrix - count0
    local2 = grouped_matrix - boundary1
    local3 = grouped_matrix - boundary2
    v0 = tl.load(
        q0 + local0 * matrix_elements + offsets,
        mask=mask & group0,
        other=0.0,
    )
    v1 = tl.load(
        q1 + local1 * matrix_elements + offsets,
        mask=mask & group1,
        other=0.0,
    )
    v2 = tl.load(
        q2 + local2 * matrix_elements + offsets,
        mask=mask & group2,
        other=0.0,
    )
    v3 = tl.load(
        q3 + local3 * matrix_elements + offsets,
        mask=mask & group3,
        other=0.0,
    )
    values = tl.where(
        group0, v0, tl.where(group1, v1, tl.where(group2, v2, v3))
    )
    original_matrix = tl.load(permutation + grouped_matrix).to(tl.int64)
    tl.store(
        output_q + original_matrix * matrix_elements + offsets,
        values,
        mask=mask,
    )
    eigen_mask = offsets < N
    e0 = tl.load(l0 + local0 * N + offsets, mask=eigen_mask & group0, other=0.0)
    e1 = tl.load(l1 + local1 * N + offsets, mask=eigen_mask & group1, other=0.0)
    e2 = tl.load(l2 + local2 * N + offsets, mask=eigen_mask & group2, other=0.0)
    e3 = tl.load(l3 + local3 * N + offsets, mask=eigen_mask & group3, other=0.0)
    eigenvalues = tl.where(
        group0, e0, tl.where(group1, e1, tl.where(group2, e2, e3))
    )
    tl.store(
        output_l + original_matrix * N + offsets,
        eigenvalues,
        mask=eigen_mask,
    )


@triton.jit
def _scatter_exact_transpose_grouped(
    exact_storage,
    exact_l,
    permutation,
    output_q,
    output_l,
    grouped_offset: tl.constexpr,
    N: tl.constexpr,
    TILE: tl.constexpr,
):
    local_matrix = tl.program_id(0)
    output_row_tile = tl.program_id(1)
    output_column_tile = tl.program_id(2)
    lane_i = tl.arange(0, TILE)[:, None]
    lane_j = tl.arange(0, TILE)[None, :]
    # cuSOLVER wrote column-major Q into row-major storage, so the source is
    # Q.T.  Read a coalesced source tile and transpose it before the store.
    source_row = output_column_tile * TILE + lane_i
    source_column = output_row_tile * TILE + lane_j
    tile = tl.load(
        exact_storage
        + local_matrix * N * N
        + source_row * N
        + source_column
    )
    tile = tl.trans(tile)
    output_row = output_row_tile * TILE + lane_i
    output_column = output_column_tile * TILE + lane_j
    original_matrix = tl.load(
        permutation + grouped_offset + local_matrix
    ).to(tl.int64)
    tl.store(
        output_q
        + original_matrix * N * N
        + output_row * N
        + output_column,
        tile,
    )
    if output_column_tile == 0:
        eigen = output_row_tile * TILE + tl.arange(0, TILE)
        tl.store(
            output_l + original_matrix * N + eigen,
            tl.load(exact_l + local_matrix * N + eigen),
        )


class EventTrace:
    def __init__(self) -> None:
        self.records: list[tuple[str, torch.cuda.Event, torch.cuda.Event]] = []

    def run(self, name: str, function: Callable[[], Any]):
        begin = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        begin.record()
        output = function()
        end.record()
        self.records.append((name, begin, end))
        return output

    def resolve(self) -> dict[str, float]:
        rows: dict[str, float] = defaultdict(float)
        for name, begin, end in self.records:
            rows[name] += begin.elapsed_time(end)
        return dict(rows)


def partition_masks(
    repeated: torch.Tensor, stats: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    trace = stats[:, 0]
    frobenius_squared = stats[:, 1].clamp_min(1.0e-30)
    dynamic = stats[:, 3] / stats[:, 2].clamp_min(1.0e-30)
    ratio = trace / frobenius_squared.sqrt()
    dense = (
        (dynamic > 1.0e3)
        & (dynamic < 1.0e6)
        & (ratio.abs() < 0.5)
    )
    repeated = repeated & ~dense
    exact = ~(dense | repeated)
    return dense, repeated, exact


def expanded_partition_masks(
    repeated: torch.Tensor, stats: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    dense, repeated_mask, _ = partition_masks(repeated, stats)
    dynamic = stats[:, 3] / stats[:, 2].clamp_min(1.0e-30)
    ratio = stats[:, 0] / stats[:, 1].clamp_min(1.0e-30).sqrt()
    rowscale = dynamic >= 1.0e6
    clustered = (dynamic < 1.01) & (ratio > 1.0) & ~repeated_mask
    repeated_mask = repeated_mask & ~(rowscale | clustered)
    exact = ~(dense | repeated_mask | rowscale | clustered)
    return dense, repeated_mask, rowscale, clustered, exact


def second_newton(vectors: torch.Tensor) -> torch.Tensor:
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    eye = torch.eye(1024, device=vectors.device).expand(
        vectors.shape[0], -1, -1
    )
    vectors = 0.5 * vectors @ (3.0 * eye - vectors.mT @ vectors)
    torch.set_float32_matmul_precision(previous)
    return vectors


@torch.no_grad()
def profiled_partition(
    data: torch.Tensor,
    repeated: torch.Tensor,
    stats: torch.Tensor,
    event_trace: EventTrace,
):
    dense, repeated, exact = event_trace.run(
        "partition_mask_math", lambda: partition_masks(repeated, stats)
    )
    vectors = torch.empty_like(data)
    values = torch.empty(data.shape[:-1], device=data.device, dtype=data.dtype)

    dense_any = event_trace.run("dense_presence_sync", lambda: bool(dense.any().item()))
    if dense_any:
        dense_data = event_trace.run(
            "dense17_pack", lambda: data[dense].contiguous()
        )
        dense_vectors, dense_values = event_trace.run(
            "dense17_solve",
            lambda: sub._dense_1024_specialized(
                dense_data, low_precision_sign=True
            ),
        )
        event_trace.run(
            "dense17_scatter",
            lambda: (vectors.__setitem__(dense, dense_vectors),
                     values.__setitem__(dense, dense_values)),
        )

    repeated_any = event_trace.run(
        "repeated_presence_sync", lambda: bool(repeated.any().item())
    )
    if repeated_any:
        repeated_data = event_trace.run(
            "repeated8_pack", lambda: data[repeated].contiguous()
        )
        repeated_vectors, repeated_values = event_trace.run(
            "repeated8_krylov",
            lambda: sub.mixed_repeated_krylov_eigh(
                repeated_data, seed_width=112
            ),
        )
        repeated_vectors = event_trace.run(
            "repeated8_second_newton",
            lambda: second_newton(repeated_vectors),
        )
        event_trace.run(
            "repeated8_scatter",
            lambda: (vectors.__setitem__(repeated, repeated_vectors),
                     values.__setitem__(repeated, repeated_values)),
        )

    exact_any = event_trace.run("exact_presence_sync", lambda: bool(exact.any().item()))
    if exact_any:
        exact_data = event_trace.run(
            "exact35_pack", lambda: data[exact].contiguous()
        )
        exact_vectors, exact_values = event_trace.run(
            "exact35_xsyev", lambda: sub._xsyev_batched_inplace(exact_data)
        )
        event_trace.run(
            "exact35_scatter",
            lambda: (vectors.__setitem__(exact, exact_vectors),
                     values.__setitem__(exact, exact_values)),
        )
    return vectors, values


@torch.no_grad()
def profiled_parent(data: torch.Tensor) -> tuple[tuple[torch.Tensor, torch.Tensor], EventTrace]:
    event_trace = EventTrace()
    total_begin = torch.cuda.Event(enable_timing=True)
    total_end = torch.cuda.Event(enable_timing=True)
    total_begin.record()
    route_flags, repeated, fast_geometric, stats = event_trace.run(
        "route", lambda: sub._e094_fused_n1024_route(data)
    )
    if route_flags != 16:
        raise RuntimeError(
            f"expected mixed repeated route 16, got {route_flags}; "
            f"fast_geometric={fast_geometric}"
        )
    output = profiled_partition(data, repeated, stats, event_trace)
    total_end.record()
    total_end.synchronize()
    event_trace.records.append(("total", total_begin, total_end))
    return output, event_trace


@torch.no_grad()
def grouped_candidate(
    data: torch.Tensor, event_trace: EventTrace | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    def phase(name: str, fn: Callable[[], Any]):
        return event_trace.run(name, fn) if event_trace is not None else fn()

    route_flags, repeated, _, stats = phase(
        "grouped_route", lambda: sub._e094_fused_n1024_route(data)
    )
    if route_flags != 16:
        raise RuntimeError(f"expected route 16, got {route_flags}")
    dense, repeated, exact = phase(
        "grouped_mask_math", lambda: partition_masks(repeated, stats)
    )
    group = torch.where(
        dense,
        torch.zeros_like(stats[:, 0], dtype=torch.int64),
        torch.where(
            repeated,
            torch.ones_like(stats[:, 0], dtype=torch.int64),
            torch.full_like(stats[:, 0], 2, dtype=torch.int64),
        ),
    )

    def make_groups():
        counts = torch.bincount(group, minlength=3).cpu().tolist()
        permutation = torch.argsort(group, stable=True)
        packed = data[permutation]
        return [int(value) for value in counts], permutation, packed

    counts, permutation, packed = phase("grouped_single_pack", make_groups)
    dense_count, repeated_count, exact_count = counts
    starts = (0, dense_count, dense_count + repeated_count)
    dense_data = packed[: starts[1]]
    repeated_data = packed[starts[1] : starts[2]]
    exact_data = packed[starts[2] :]

    dense_q, dense_l = phase(
        "grouped_dense17_solve",
        lambda: sub._dense_1024_specialized(
            dense_data, low_precision_sign=True
        ),
    )
    repeated_q, repeated_l = phase(
        "grouped_repeated8_krylov",
        lambda: sub.mixed_repeated_krylov_eigh(
            repeated_data, seed_width=112
        ),
    )
    repeated_q = phase(
        "grouped_repeated8_second_newton", lambda: second_newton(repeated_q)
    )
    _, exact_l = phase(
        "grouped_exact35_xsyev",
        lambda: sub._xsyev_batched_inplace(exact_data),
    )

    vectors = torch.empty_like(data)
    values = torch.empty(data.shape[:-1], device=data.device, dtype=data.dtype)

    def scatter_ordinary():
        ordinary_count = dense_count + repeated_count
        if ordinary_count:
            _scatter_ordinary_grouped[
                (ordinary_count, triton.cdiv(1024 * 1024, 1024))
            ](
                dense_q,
                dense_l,
                repeated_q,
                repeated_l,
                permutation,
                vectors,
                values,
                dense_count=dense_count,
                ordinary_count=ordinary_count,
                N=1024,
                BLOCK=1024,
                num_warps=8,
                num_stages=1,
            )

    phase("grouped_ordinary_scatter", scatter_ordinary)

    def scatter_exact():
        if exact_count:
            _scatter_exact_transpose_grouped[
                (exact_count, 1024 // 32, 1024 // 32)
            ](
                exact_data,
                exact_l,
                permutation,
                vectors,
                values,
                grouped_offset=starts[2],
                N=1024,
                TILE=32,
                num_warps=8,
                num_stages=1,
            )

    phase("grouped_exact_scatter", scatter_exact)
    return vectors, values


@torch.no_grad()
def expanded_grouped_candidate(
    data: torch.Tensor, event_trace: EventTrace | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """One-pack five-group DAG: dense/repeated/rowscale/clustered/exact."""
    def phase(name: str, fn: Callable[[], Any]):
        return event_trace.run(name, fn) if event_trace is not None else fn()

    route_flags, repeated, _, stats = phase(
        "expanded_route", lambda: sub._e094_fused_n1024_route(data)
    )
    if route_flags != 16:
        raise RuntimeError(f"expected route 16, got {route_flags}")

    def masks():
        return expanded_partition_masks(repeated, stats)

    dense, repeated_mask, rowscale, clustered, exact = phase(
        "expanded_mask_math", masks
    )
    group = torch.where(
        dense,
        torch.zeros_like(stats[:, 0], dtype=torch.int64),
        torch.where(
            repeated_mask,
            torch.ones_like(stats[:, 0], dtype=torch.int64),
            torch.where(
                rowscale,
                torch.full_like(stats[:, 0], 2, dtype=torch.int64),
                torch.where(
                    clustered,
                    torch.full_like(stats[:, 0], 3, dtype=torch.int64),
                    torch.full_like(stats[:, 0], 4, dtype=torch.int64),
                ),
            ),
        ),
    )

    def make_groups():
        counts = torch.bincount(group, minlength=5).cpu().tolist()
        permutation = torch.argsort(group, stable=True)
        packed = data[permutation]
        return [int(value) for value in counts], permutation, packed

    counts, permutation, packed = phase("expanded_single_pack", make_groups)
    starts = [0]
    for count in counts:
        starts.append(starts[-1] + count)
    groups = [packed[starts[i] : starts[i + 1]] for i in range(5)]
    dense_data, repeated_data, rowscale_data, clustered_data, exact_data = groups

    dense_q, dense_l = phase(
        "expanded_dense17_solve",
        lambda: sub._dense_1024_specialized(
            dense_data, low_precision_sign=True
        ),
    )
    repeated_q, repeated_l = phase(
        "expanded_repeated8_krylov",
        lambda: sub.mixed_repeated_krylov_eigh(
            repeated_data, seed_width=112
        ),
    )
    repeated_q = phase(
        "expanded_repeated8_second_newton", lambda: second_newton(repeated_q)
    )
    rowscale_q, rowscale_l = phase(
        "expanded_rowscale7_solve", lambda: rowscale1024(rowscale_data)
    )
    clustered_q, clustered_l = phase(
        "expanded_clustered4_solve",
        lambda: clustered1024(
            clustered_data, purification_steps=1, cqr_passes=1
        ),
    )
    _, exact_l = phase(
        "expanded_exact24_xsyev",
        lambda: sub._xsyev_batched_inplace(exact_data),
    )

    vectors = torch.empty_like(data)
    values = torch.empty(data.shape[:-1], device=data.device, dtype=data.dtype)
    ordinary_count = starts[4]

    def scatter_ordinary():
        _scatter_four_ordinary_grouped[
            (ordinary_count, triton.cdiv(1024 * 1024, 1024))
        ](
            dense_q,
            dense_l,
            repeated_q,
            repeated_l,
            rowscale_q,
            rowscale_l,
            clustered_q,
            clustered_l,
            permutation,
            vectors,
            values,
            count0=counts[0],
            count1=counts[1],
            count2=counts[2],
            ordinary_count=ordinary_count,
            N=1024,
            BLOCK=1024,
            num_warps=8,
            num_stages=1,
        )

    phase("expanded_ordinary_scatter", scatter_ordinary)

    def scatter_exact():
        _scatter_exact_transpose_grouped[
            (counts[4], 1024 // 32, 1024 // 32)
        ](
            exact_data,
            exact_l,
            permutation,
            vectors,
            values,
            grouped_offset=starts[4],
            N=1024,
            TILE=32,
            num_warps=8,
            num_stages=1,
        )

    phase("expanded_exact_scatter", scatter_exact)
    return vectors, values


@torch.no_grad()
def whole60_xsyev(data: torch.Tensor):
    scratch = data.clone()
    return sub._xsyev_batched_inplace(scratch)


def timed(
    function: Callable[[], Any], *, repeats: int, cold_l2: bool = True
) -> tuple[float, list[float], Any]:
    output = None
    for _ in range(2):
        output = function()
        del output
    torch.cuda.synchronize()
    samples: list[float] = []
    for _ in range(repeats):
        if cold_l2:
            clear_l2_cache()
        begin = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        begin.record()
        output = function()
        end.record()
        end.synchronize()
        samples.append(begin.elapsed_time(end))
    return statistics.median(samples), samples, output


def paired_ab(
    data: torch.Tensor,
    candidate: Callable[[torch.Tensor], Any],
    *,
    pairs: int,
) -> dict[str, Any]:
    for _ in range(2):
        sub.custom_kernel(data)
        candidate(data)
    torch.cuda.synchronize()
    baseline: list[float] = []
    variant: list[float] = []
    output = None
    for pair in range(pairs):
        order = (False, True) if pair % 2 == 0 else (True, False)
        for use_candidate in order:
            clear_l2_cache()
            begin = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            begin.record()
            result = candidate(data) if use_candidate else sub.custom_kernel(data)
            end.record()
            end.synchronize()
            sample = begin.elapsed_time(end)
            if use_candidate:
                variant.append(sample)
                output = result
            else:
                baseline.append(sample)
    baseline_median = statistics.median(baseline)
    candidate_median = statistics.median(variant)
    return {
        "pairs": pairs,
        "order": "AB/BA alternating",
        "baseline_ms": baseline_median,
        "baseline_samples_ms": baseline,
        "candidate_ms": candidate_median,
        "candidate_samples_ms": variant,
        "speedup": baseline_median / candidate_median,
        "improvement_fraction": 1.0 - candidate_median / baseline_median,
        "output": output,
    }


def paired_functions(
    function_a: Callable[[], Any],
    function_b: Callable[[], Any],
    *,
    pairs: int,
) -> dict[str, Any]:
    for _ in range(2):
        function_a()
        function_b()
    torch.cuda.synchronize()
    samples_a: list[float] = []
    samples_b: list[float] = []
    for pair in range(pairs):
        order = (False, True) if pair % 2 == 0 else (True, False)
        for use_b in order:
            clear_l2_cache()
            begin = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            begin.record()
            (function_b if use_b else function_a)()
            end.record()
            end.synchronize()
            (samples_b if use_b else samples_a).append(
                begin.elapsed_time(end)
            )
    median_a = statistics.median(samples_a)
    median_b = statistics.median(samples_b)
    return {
        "pairs": pairs,
        "a_median_ms": median_a,
        "a_samples_ms": samples_a,
        "b_median_ms": median_b,
        "b_samples_ms": samples_b,
        "a_minus_b_ms": median_a - median_b,
    }


@torch.no_grad()
def make_ablation(
    data: torch.Tensor,
    skip: str,
    cached_route,
    cached_groups: dict[str, tuple[torch.Tensor, torch.Tensor]],
    cached_full: tuple[torch.Tensor, torch.Tensor],
):
    def partition(local_data, repeated, stats):
        dense, repeated, exact = partition_masks(repeated, stats)
        vectors = torch.empty_like(local_data)
        values = torch.empty(local_data.shape[:-1], device=local_data.device)
        groups = (("dense", dense), ("repeated", repeated), ("exact", exact))
        for name, mask in groups:
            if skip == name:
                q, l = cached_groups[name]
            elif name == "dense":
                q, l = sub._dense_1024_specialized(
                    local_data[mask].contiguous(), low_precision_sign=True
                )
            elif name == "repeated":
                local = local_data[mask].contiguous()
                q, l = sub.mixed_repeated_krylov_eigh(local, seed_width=112)
                if skip != "newton":
                    q = second_newton(q)
            else:
                local = local_data[mask].contiguous()
                q, l = sub._xsyev_batched_inplace(local)
            if skip != "scatter":
                vectors[mask], values[mask] = q, l
        if skip == "scatter":
            return cached_full
        return vectors, values

    original_partition = sub._mixed_1024_repeated_partitioned
    original_route = sub._e094_fused_n1024_route
    sub._mixed_1024_repeated_partitioned = partition
    if skip == "route":
        sub._e094_fused_n1024_route = lambda _: cached_route

    def call(_):
        try:
            return sub.custom_kernel(data)
        finally:
            sub._mixed_1024_repeated_partitioned = original_partition
            sub._e094_fused_n1024_route = original_route

    # paired_ab invokes the same closure repeatedly, so install/restore for
    # every invocation rather than leaking a monkeypatch between variants.
    def repeatable(_):
        sub._mixed_1024_repeated_partitioned = partition
        if skip == "route":
            sub._e094_fused_n1024_route = lambda __: cached_route
        try:
            return sub.custom_kernel(data)
        finally:
            sub._mixed_1024_repeated_partitioned = original_partition
            sub._e094_fused_n1024_route = original_route

    # Restore the eager installation made above before returning the closure.
    sub._mixed_1024_repeated_partitioned = original_partition
    sub._e094_fused_n1024_route = original_route
    return repeatable


def strip_output(record: dict[str, Any]) -> dict[str, Any]:
    row = dict(record)
    row.pop("output", None)
    return row


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pairs", type=int, default=10)
    parser.add_argument("--phase-repeats", type=int, default=7)
    parser.add_argument("--ablation-pairs", type=int, default=6)
    parser.add_argument(
        "--json-out",
        type=Path,
        default=Path("results/bw430_mixed1024_grouped_profile.json"),
    )
    args = parser.parse_args()

    submission_path = Path(sub.__file__)
    submission_hash = hashlib.sha256(submission_path.read_bytes()).hexdigest()
    data = generate_input(60, 1024, 2, ACTUAL_SEED, "mixed")

    # Warm every current production path and the integrated Xsyev workspace.
    for _ in range(2):
        sub.custom_kernel(data)
    torch.cuda.synchronize()

    route = sub._e094_fused_n1024_route(data)
    _, repeated, _, stats = route
    dense, repeated, exact = partition_masks(repeated, stats)
    (
        expanded_dense,
        expanded_repeated,
        rowscale,
        clustered,
        exact24,
    ) = expanded_partition_masks(repeated, stats)
    exact31 = exact & ~clustered
    exact28 = exact & ~rowscale
    counts = {
        "dense": int(dense.sum().item()),
        "repeated": int(repeated.sum().item()),
        "exact": int(exact.sum().item()),
        "rowscale": int(rowscale.sum().item()),
        "clustered": int(clustered.sum().item()),
        "exact_without_clustered": int(exact31.sum().item()),
        "exact_without_rowscale": int(exact28.sum().item()),
        "exact_without_both": int(exact24.sum().item()),
    }

    result: dict[str, Any] = {
        "submission_sha256": submission_hash,
        "device": torch.cuda.get_device_name(),
        "declared_seed": DECLARED_SEED,
        "actual_seed": ACTUAL_SEED,
        "counts": counts,
        "queue_model": "single PyTorch default CUDA queue; no auxiliary streams",
    }

    def xsyev_group(mask: torch.Tensor):
        local = data[mask].contiguous()
        return sub._xsyev_batched_inplace(local)

    batch_curve: dict[str, Any] = {}
    curve_masks = {
        "exact31_remove_clustered4": exact31,
        "exact28_remove_rowscale7": exact28,
        "exact24_remove_both": exact24,
    }
    for label, mask in curve_masks.items():
        row = paired_functions(
            lambda: xsyev_group(exact),
            lambda mask=mask: xsyev_group(mask),
            pairs=max(6, args.ablation_pairs),
        )
        output = xsyev_group(mask)
        torch.cuda.synchronize()
        row["batch"] = int(mask.sum().item())
        row["checker"] = check_implementation(data[mask].contiguous(), output)
        batch_curve[label] = row

    steady_curve: dict[str, Any] = {}
    for label, mask in {"exact35": exact, **curve_masks}.items():
        median, samples, output = timed(
            lambda mask=mask: xsyev_group(mask),
            repeats=max(9, args.phase_repeats),
        )
        steady_curve[label] = {
            "batch": int(mask.sum().item()),
            "median_ms": median,
            "samples_ms": samples,
            "checker": check_implementation(data[mask].contiguous(), output),
        }
    batch_curve["steady_state"] = steady_curve

    rowscale_ms, rowscale_samples, rowscale_output = timed(
        lambda: rowscale1024(data[rowscale].contiguous()),
        repeats=max(7, args.phase_repeats),
    )
    clustered_ms, clustered_samples, clustered_output = timed(
        lambda: clustered1024(
            data[clustered].contiguous(), purification_steps=1, cqr_passes=1
        ),
        repeats=max(7, args.phase_repeats),
    )
    batch_curve["specialists"] = {
        "rowscale7_ms": rowscale_ms,
        "rowscale7_samples_ms": rowscale_samples,
        "rowscale7_checker": check_implementation(
            data[rowscale].contiguous(), rowscale_output
        ),
        "clustered4_ms": clustered_ms,
        "clustered4_samples_ms": clustered_samples,
        "clustered4_checker": check_implementation(
            data[clustered].contiguous(), clustered_output
        ),
    }
    steady35 = steady_curve["exact35"]["median_ms"]
    saved_cluster = (
        steady35
        - steady_curve["exact31_remove_clustered4"]["median_ms"]
    )
    saved_rowscale = (
        steady35
        - steady_curve["exact28_remove_rowscale7"]["median_ms"]
    )
    saved_both = (
        steady35 - steady_curve["exact24_remove_both"]["median_ms"]
    )
    batch_curve["marginal_closure"] = {
        "clustered4_xsyev_saved_ms": saved_cluster,
        "clustered4_specialist_ms": clustered_ms,
        "clustered4_net_ms": saved_cluster - clustered_ms,
        "rowscale7_xsyev_saved_ms": saved_rowscale,
        "rowscale7_specialist_ms": rowscale_ms,
        "rowscale7_net_ms": saved_rowscale - rowscale_ms,
        "combined_xsyev_saved_ms": saved_both,
        "combined_specialists_ms": rowscale_ms + clustered_ms,
        "combined_net_ms": saved_both - rowscale_ms - clustered_ms,
    }
    result["xsyev_batch_curve_and_specialist_closure"] = batch_curve

    baseline_ms, baseline_samples, baseline_output = timed(
        lambda: sub.custom_kernel(data), repeats=max(args.phase_repeats, 10)
    )
    result["production_parent"] = {
        "median_ms": baseline_ms,
        "samples_ms": baseline_samples,
        "checker": check_implementation(data, baseline_output),
    }

    phase_rows: list[dict[str, float]] = []
    phase_output = None
    for _ in range(args.phase_repeats):
        clear_l2_cache()
        phase_output, event_trace = profiled_parent(data)
        phase_rows.append(event_trace.resolve())
    phase_names = sorted({name for row in phase_rows for name in row})
    phase_medians = {
        name: statistics.median(row.get(name, 0.0) for row in phase_rows)
        for name in phase_names
    }
    result["event_phase_profile"] = {
        "medians_ms": phase_medians,
        "samples_ms": phase_rows,
        "checker": check_implementation(data, phase_output),
    }

    grouped = paired_ab(data, grouped_candidate, pairs=args.pairs)
    grouped_output = grouped["output"]
    grouped_checker = check_implementation(data, grouped_output)
    result["grouped_one_pack_two_scatter_ab"] = {
        **strip_output(grouped),
        "checker": grouped_checker,
    }

    grouped_phase_rows: list[dict[str, float]] = []
    for _ in range(args.phase_repeats):
        clear_l2_cache()
        trace = EventTrace()
        grouped_candidate(data, trace)
        torch.cuda.synchronize()
        grouped_phase_rows.append(trace.resolve())
    grouped_phase_names = sorted(
        {name for row in grouped_phase_rows for name in row}
    )
    result["grouped_event_phase_profile"] = {
        "medians_ms": {
            name: statistics.median(
                row.get(name, 0.0) for row in grouped_phase_rows
            )
            for name in grouped_phase_names
        },
        "samples_ms": grouped_phase_rows,
    }

    expanded = paired_ab(data, expanded_grouped_candidate, pairs=args.pairs)
    expanded_output = expanded["output"]
    expanded_checker = check_implementation(data, expanded_output)
    expanded_steady_ms, expanded_steady_samples, expanded_steady_output = timed(
        lambda: expanded_grouped_candidate(data),
        repeats=max(10, args.phase_repeats),
    )
    result["expanded_five_group_ab"] = {
        **strip_output(expanded),
        "checker": expanded_checker,
        "groups": ["dense17", "repeated8", "rowscale7", "clustered4", "exact24"],
        "steady_state_median_ms": expanded_steady_ms,
        "steady_state_samples_ms": expanded_steady_samples,
        "steady_state_checker": check_implementation(
            data, expanded_steady_output
        ),
    }
    expanded_phase_rows: list[dict[str, float]] = []
    for _ in range(args.phase_repeats):
        clear_l2_cache()
        trace = EventTrace()
        expanded_grouped_candidate(data, trace)
        torch.cuda.synchronize()
        expanded_phase_rows.append(trace.resolve())
    expanded_phase_names = sorted(
        {name for row in expanded_phase_rows for name in row}
    )
    result["expanded_event_phase_profile"] = {
        "medians_ms": {
            name: statistics.median(
                row.get(name, 0.0) for row in expanded_phase_rows
            )
            for name in expanded_phase_names
        },
        "samples_ms": expanded_phase_rows,
    }

    # Build exact cached branch outputs once for marginal removal ablations.
    cached_full = baseline_output
    cached_groups = {
        "dense": (
            cached_full[0][dense].contiguous(), cached_full[1][dense].contiguous()
        ),
        "repeated": (
            cached_full[0][repeated].contiguous(),
            cached_full[1][repeated].contiguous(),
        ),
        "exact": (
            cached_full[0][exact].contiguous(), cached_full[1][exact].contiguous()
        ),
    }
    marginals = {}
    for skip in ("route", "dense", "repeated", "newton", "exact", "scatter"):
        variant = make_ablation(
            data, skip, route, cached_groups, cached_full
        )
        row = paired_ab(data, variant, pairs=args.ablation_pairs)
        # Positive marginal means the production work costs this much.
        row["removed_work_marginal_ms"] = (
            row["baseline_ms"] - row["candidate_ms"]
        )
        marginals[skip] = strip_output(row)
    result["paired_marginal_ablations"] = marginals

    whole = paired_ab(data, whole60_xsyev, pairs=args.pairs)
    result["whole60_xsyev_ab"] = {
        **strip_output(whole),
        "checker": check_implementation(data, whole["output"]),
    }

    target_ms = 0.95 * result["production_parent"]["median_ms"]
    grouped_pass = bool(grouped_checker[0]) and (
        grouped["improvement_fraction"] >= 0.05
    )
    expanded_steady_improvement = 1.0 - expanded_steady_ms / baseline_ms
    expanded_pass = bool(expanded_checker[0]) and (
        expanded_steady_improvement >= 0.05
    )
    whole_pass = bool(result["whole60_xsyev_ab"]["checker"][0]) and (
        whole["improvement_fraction"] >= 0.05
    )
    exact_marginal = marginals["exact"]["removed_work_marginal_ms"]
    front_back_oracle = (
        marginals["route"]["removed_work_marginal_ms"]
        + marginals["scatter"]["removed_work_marginal_ms"]
    )
    result["kill_criteria"] = {
        "minimum_end_to_end_improvement_fraction": 0.05,
        "target_ms": target_ms,
        "grouped_candidate_promotes": grouped_pass,
        "expanded_five_group_promotes": expanded_pass,
        "expanded_steady_improvement_fraction": expanded_steady_improvement,
        "whole60_xsyev_promotes": whole_pass,
        "exact_marginal_ms": exact_marginal,
        "exact_fraction_of_parent": exact_marginal / baseline_ms,
        "route_plus_scatter_perfect_oracle_ms": front_back_oracle,
        "route_plus_scatter_oracle_reaches_5pct": front_back_oracle
        >= 0.05 * baseline_ms,
        "specialist_marginal_closure": batch_curve["marginal_closure"],
        "decision": (
            "promote expanded five-group one-pack DAG"
            if expanded_pass
            else "promote grouped one-pack DAG"
            if grouped_pass
            else "kill default-queue regrouping; optimize Xsyev/exact arithmetic"
        ),
        "reason": (
            "The three-group route leaves XsyevBatched exact35 as one grouped "
            "library call. The expanded DAG reduces that call to exact24 by "
            "routing rowscale7 and clustered4 to validated specialists; all "
            "five groups share one permutation pack and fused output scatters."
        ),
    }

    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
