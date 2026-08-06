"""Combine E549's split companion control with a symmetric tile update."""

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
from research.bw478_e549_symmetric_update import (
    symmetric_update_upper_kernel,
    triangular_pairs,
)
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
EXPECTED_HASH = "7e1961d8cc12841582b15563d8c708fc79bdad336eab792079237b997cea7542"
ROTATIONS = (17, 5907, 99173, 20260703)
ORIGINAL_BLOCK_UPDATE = sub._compact_block_update


def source_hash():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def matrix_for(global_seed=None):
    declared = 770002
    if global_seed is not None:
        declared = _combine(declared, global_seed)
    return generate_input(
        60, 1024, 2, benchmark_input_seed(declared), "mixed"
    )


def exact_mask(data):
    _, repeated, _, stats = sub._e094_fused_n1024_route(data)
    dynamic = stats[:, 3] / stats[:, 2].clamp_min(1.0e-30)
    ratio = stats[:, 0] / stats[:, 1].clamp_min(1.0e-30).sqrt()
    dense = (
        (dynamic > 1.0e3)
        & (dynamic < 1.0e6)
        & (ratio.abs() < 0.5)
    )
    clustered = (dynamic < 1.01) & (ratio > 1.0) & ~repeated
    repeated = repeated & ~(dense | clustered)
    return ~(dense | repeated | clustered)


@torch.no_grad()
def dense_exact(data):
    exact = data[exact_mask(data)].contiguous()
    native = sub._e549_native_band32_mask(exact)
    return exact[~native].contiguous()


def candidate_block_update(
    matrix: torch.Tensor,
    panel: torch.Tensor,
    triangular: torch.Tensor,
    *,
    active_start: int,
    precision: str,
):
    batch = matrix.shape[0]
    n = matrix.shape[-1]
    panel_rows = n - active_start
    tiles = triton.cdiv(n, 64)
    product = torch.empty((batch, n, 32), device=matrix.device)
    sub._compact_matrix_panel_kernel[(batch, tiles)](
        matrix,
        panel,
        product,
        n,
        active_start,
        panel_rows,
        block_m=64,
        block_k=64,
        use_tf32x3=precision == "tf32x3",
        num_warps=8,
        num_stages=3,
    )
    control = torch.empty((batch, 32, 32), device=matrix.device)
    sub._compact_control_once_kernel[(batch,)](
        product,
        panel,
        triangular,
        control,
        n,
        active_start,
        panel_rows,
        block_k=64,
        num_warps=8,
        num_stages=2,
    )
    companion = torch.empty_like(product)
    sub._compact_companion_apply_kernel[(batch, tiles)](
        product,
        panel,
        triangular,
        control,
        companion,
        n,
        active_start,
        panel_rows,
        block_m=64,
        num_warps=8,
        num_stages=2,
    )
    output = torch.empty_like(matrix)
    pair_rows, pair_columns = triangular_pairs(matrix.device.index, tiles)
    symmetric_update_upper_kernel[(batch, pair_rows.numel())](
        matrix,
        panel,
        companion,
        output,
        pair_rows,
        pair_columns,
        n,
        active_start,
        panel_rows,
        block=64,
        use_tf32x3=precision == "tf32x3",
        num_warps=8,
        num_stages=2,
    )
    return output


@contextlib.contextmanager
def variant(candidate):
    sub._compact_block_update = (
        candidate_block_update if candidate else ORIGINAL_BLOCK_UPDATE
    )
    try:
        yield
    finally:
        sub._compact_block_update = ORIGINAL_BLOCK_UPDATE


@torch.no_grad()
def parent(data, candidate):
    with variant(candidate):
        return sub.custom_kernel(data)


@torch.no_grad()
def stage(matrix, candidate):
    with variant(candidate):
        return sub.dense_to_band32(
            matrix, precision="tf32", save_panels=True
        )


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


def paired(functions, pairs):
    for function in functions.values():
        function()
    torch.cuda.synchronize()
    samples = {name: [] for name in functions}
    savings = []
    for index in range(pairs):
        order = tuple(functions) if index % 2 == 0 else tuple(reversed(functions))
        local = {}
        for name in order:
            local[name] = elapsed(functions[name])
            samples[name].append(local[name])
        savings.append(local["production"] - local["candidate"])
    return {
        "samples_ms": samples,
        "median_ms": {
            name: statistics.median(values) for name, values in samples.items()
        },
        "paired_saving_ms": statistics.median(savings),
        "wins": sum(value > 0 for value in savings),
        "pairs": pairs,
    }


@torch.no_grad()
def main():
    if source_hash() != EXPECTED_HASH:
        raise RuntimeError(f"source drift: {source_hash()}")
    if int(torch.cuda.current_stream().cuda_stream) != int(
        torch.cuda.default_stream().cuda_stream
    ):
        raise RuntimeError("non-default stream")
    data = matrix_for()
    dense = dense_exact(data)
    production = parent(data, False)
    candidate = parent(data, True)
    checks = {
        "production": check_implementation(data, production),
        "candidate": check_implementation(data, candidate),
    }
    result = {
        "experiment": "E651 E549 symmetric update plus split control",
        "source_hash": EXPECTED_HASH,
        "counts": {"dense_exact": dense.shape[0]},
        "checks": checks,
        "stage24": paired(
            {
                "production": lambda: stage(dense, False),
                "candidate": lambda: stage(dense, True),
            },
            24,
        ),
        "parent32": paired(
            {
                "production": lambda: parent(data, False),
                "candidate": lambda: parent(data, True),
            },
            32,
        ),
        "rotations": [],
    }
    if checks["candidate"][0] and result["parent32"]["paired_saving_ms"] > 0.2:
        for seed in ROTATIONS:
            rotated = matrix_for(seed)
            output = parent(rotated, True)
            checker = check_implementation(rotated, output)
            result["rotations"].append({"seed": seed, "checker": checker})
            print(seed, checker, flush=True)
    result["promote"] = bool(
        checks["candidate"][0]
        and result["stage24"]["paired_saving_ms"] > 0.2
        and result["parent32"]["paired_saving_ms"] > 0.2
        and len(result["rotations"]) == len(ROTATIONS)
        and all(row["checker"][0] for row in result["rotations"])
    )
    result["source_hash_after"] = source_hash()
    (ROOT / "results/e651_e549_symmetric_split_update.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )
    print(json.dumps({
        "stage": result["stage24"],
        "parent": result["parent32"],
        "promote": result["promote"],
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
