"""Recheck a production-shaped rowscale-only mixed1024 partition.

BW430's five-way experiment mixed a slightly profitable rowscale leaf with a
neutral clustered leaf and showed a strong call-order effect.  This isolates
the rowscale decision while retaining the current one-pack/two-scatter layout
and the single default CUDA queue.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.bw430_mixed1024_grouped_profile import (
    _scatter_exact_transpose_grouped,
    _scatter_four_ordinary_grouped,
    paired_ab,
    second_newton,
    strip_output,
)
from research.e291_mixed1024_rowscale_partition import rowscale1024


@torch.no_grad()
def rowscale_grouped(data: torch.Tensor):
    route_flags, repeated, _, stats = sub._e094_fused_n1024_route(data)
    if route_flags != 16:
        raise RuntimeError(f"expected route 16, got {route_flags}")

    trace = stats[:, 0]
    frobenius_squared = stats[:, 1].clamp_min(1.0e-30)
    dynamic = stats[:, 3] / stats[:, 2].clamp_min(1.0e-30)
    ratio = trace / frobenius_squared.sqrt()
    dense = (
        (dynamic > 1.0e3)
        & (dynamic < 1.0e6)
        & (ratio.abs() < 0.5)
    )
    rowscale = dynamic >= 1.0e6
    repeated = repeated & ~(dense | rowscale)
    group = torch.where(
        dense,
        torch.zeros_like(trace, dtype=torch.int64),
        torch.where(
            repeated,
            torch.ones_like(trace, dtype=torch.int64),
            torch.where(
                rowscale,
                torch.full_like(trace, 2, dtype=torch.int64),
                torch.full_like(trace, 4, dtype=torch.int64),
            ),
        ),
    )
    raw_counts = torch.bincount(group, minlength=5).cpu().tolist()
    counts = [int(value) for value in raw_counts]
    if counts[3] != 0:
        raise RuntimeError(f"reserved group unexpectedly nonempty: {counts}")
    permutation = torch.argsort(group, stable=True)
    packed = data[permutation]
    starts = [0]
    for count in counts:
        starts.append(starts[-1] + count)
    dense_data = packed[starts[0] : starts[1]]
    repeated_data = packed[starts[1] : starts[2]]
    rowscale_data = packed[starts[2] : starts[3]]
    exact_data = packed[starts[4] : starts[5]]

    dense_q, dense_l = sub._dense_1024_specialized(
        dense_data, low_precision_sign=True
    )
    repeated_q, repeated_l = sub.mixed_repeated_krylov_eigh(
        repeated_data, seed_width=112
    )
    repeated_q = second_newton(repeated_q)
    rowscale_q, rowscale_l = rowscale1024(rowscale_data)
    empty_q = data.new_empty((0, 1024, 1024))
    empty_l = data.new_empty((0, 1024))
    _, exact_l = sub._xsyev_batched_inplace(exact_data)

    vectors = torch.empty_like(data)
    values = torch.empty(data.shape[:-1], device=data.device, dtype=data.dtype)
    ordinary_count = starts[4]
    _scatter_four_ordinary_grouped[
        (ordinary_count, (1024 * 1024 + 1023) // 1024)
    ](
        dense_q,
        dense_l,
        repeated_q,
        repeated_l,
        rowscale_q,
        rowscale_l,
        empty_q,
        empty_l,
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
    return vectors, values


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pairs", type=int, default=24)
    parser.add_argument(
        "--json-out",
        type=Path,
        default=Path("results/bw440_rowscale_only_recheck.json"),
    )
    args = parser.parse_args()
    seed = benchmark_input_seed(770002)
    data = generate_input(60, 1024, 2, seed, "mixed")
    record = paired_ab(data, rowscale_grouped, pairs=args.pairs)
    output = record["output"]
    check = check_implementation(data, output)
    result = {
        "device": torch.cuda.get_device_name(),
        "declared_seed": 770002,
        "actual_seed": seed,
        "queue": "single current/default CUDA queue",
        "parent_ab": strip_output(record),
        "checker": check,
        "decision": (
            "promote candidate for rotations"
            if check[0] and record["improvement_fraction"] >= 0.005
            else "close"
        ),
    }
    args.json_out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
