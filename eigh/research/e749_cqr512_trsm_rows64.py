"""Screen ROWS64 tiling for the two rank-256 solves in CQR512."""

from __future__ import annotations

import contextlib
import hashlib
import json
from pathlib import Path
import statistics
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import submission as sub
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.tmp_cqr_tf32x3 import trsm256_rows64
from utils import clear_l2_cache


EXPECTED_HASH = "ef84b742ea4eeb5f1c5ac82eb1f4165b74205361e249f04d9845d36b0a480cda"
OUTPUT = ROOT / "results/e749_cqr512_trsm_rows64.json"
ORIGINAL = sub._e084_solve512
ROTATIONS = (17, 5907, 99173, 20260703)


def source_hash():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


@torch.no_grad()
def solve_rows64(matrix, factors, *, warps):
    l00, l10, l11 = factors
    rows = matrix.shape[1]
    output = torch.empty(
        (matrix.shape[0], rows, 512),
        device=matrix.device,
        dtype=matrix.dtype,
    )
    y0 = trsm256_rows64(
        matrix, l00,
        source_rows=rows, source_columns=512,
        row_offset=0, column_offset=0, rows=rows,
        destination=output, destination_column_offset=0,
        warps=warps,
    )
    residual = torch.baddbmm(
        matrix[:, :, 256:], y0, l10.mT, beta=1.0, alpha=-1.0
    )
    trsm256_rows64(
        residual, l11,
        source_rows=rows, source_columns=256,
        row_offset=0, column_offset=0, rows=rows,
        destination=output, destination_column_offset=256,
        warps=warps,
    )
    return output


@contextlib.contextmanager
def variant(warps):
    sub._e084_solve512 = (
        ORIGINAL if warps is None
        else lambda matrix, factors: solve_rows64(
            matrix, factors, warps=warps
        )
    )
    try:
        yield
    finally:
        sub._e084_solve512 = ORIGINAL


@torch.no_grad()
def parent(matrix, warps):
    with variant(warps):
        return sub.custom_kernel(matrix)


def checked(data, output):
    result = check_implementation(data, output)
    finite = bool(torch.isfinite(output[0]).all() and torch.isfinite(output[1]).all())
    return {"passed": bool(result[0] and finite), "checker": result, "finite": finite}


def elapsed(function):
    clear_l2_cache()
    start, stop = torch.cuda.Event(True), torch.cuda.Event(True)
    start.record(); output = function(); stop.record(); stop.synchronize()
    value = float(start.elapsed_time(stop)); del output; return value


def paired(old, new, pairs):
    for fn in (old, new, new, old): output = fn(); del output
    torch.cuda.synchronize()
    samples = {"production": [], "candidate": []}; savings = []
    for index in range(pairs):
        order = (("production", old), ("candidate", new))
        if index & 1: order = tuple(reversed(order))
        row = {}
        for label, fn in order:
            row[label] = elapsed(fn); samples[label].append(row[label])
        savings.append(row["production"] - row["candidate"])
    return {
        "pairs": pairs,
        "production_median_ms": statistics.median(samples["production"]),
        "candidate_median_ms": statistics.median(samples["candidate"]),
        "median_paired_saving_ms": statistics.median(savings),
        "candidate_wins": sum(x > 0 for x in savings),
        "samples_ms": samples, "paired_savings_ms": savings,
    }


def matrix_for(rotation=None):
    declared = 75342 if rotation is None else _combine(75342, rotation)
    return generate_input(
        60, 1024, 2, benchmark_input_seed(declared), "dense"
    ), declared


@torch.no_grad()
def main():
    if source_hash() != EXPECTED_HASH:
        raise RuntimeError(f"source drift: {source_hash()}")
    data, _ = matrix_for()
    rhs = data[:, :, :512].contiguous()
    old_precision = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    gram = rhs.mT @ rhs
    factors = sub._e084_factor512(gram, 1.0e-6)
    torch.set_float32_matmul_precision(old_precision)
    reference = ORIGINAL(rhs, factors)
    screens = {}
    survivors = []
    for warps in (4, 8):
        candidate = solve_rows64(rhs, factors, warps=warps)
        maximum = float((reference - candidate).abs().amax().item())
        timing = paired(
            lambda: ORIGINAL(rhs, factors),
            lambda warps=warps: solve_rows64(rhs, factors, warps=warps),
            24,
        )
        screens[str(warps)] = {"max_abs_diff": maximum, "solve": timing}
        if timing["median_paired_saving_ms"] >= 0.1:
            survivors.append(warps)
        print(warps, screens[str(warps)], flush=True)
    for warps in survivors:
        output = parent(data, warps)
        check = checked(data, output)
        rows = []
        safe = check["passed"]
        for rotation in ROTATIONS:
            matrix, declared = matrix_for(rotation)
            local = parent(matrix, warps)
            row = {
                "rotation": rotation, "declared_seed": declared,
                "check": checked(matrix, local),
            }
            rows.append(row); safe &= row["check"]["passed"]
        parent_timing = None
        if safe:
            parent_timing = paired(
                lambda: parent(data, None),
                lambda warps=warps: parent(data, warps),
                24,
            )
        screens[str(warps)].update(
            check=check, rows=rows, safe=safe, parent=parent_timing
        )
    promoted = [
        warps for warps in survivors
        if screens[str(warps)].get("safe")
        and screens[str(warps)]["parent"]["median_paired_saving_ms"] >= 0.3
        and screens[str(warps)]["parent"]["candidate_wins"] >= 18
    ]
    result = {
        "experiment": "E749 CQR512 TRSM ROWS64 tiling",
        "submission_sha256": source_hash(), "screens": screens,
        "promoted": promoted, "decision": "GO" if promoted else "NO_GO",
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
