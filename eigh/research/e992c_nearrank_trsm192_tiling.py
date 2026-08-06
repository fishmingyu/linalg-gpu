"""E992c: preserve all nearrank CQR192 checkpoints, retile their TRSM."""

from __future__ import annotations

from contextlib import contextmanager
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import statistics

import torch

import submission as sub
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "74d6b9f36e8e5399b4eb4442db3d45e0da7de20e0b8377a1a6419d63a21caab7"
OUTPUT = ROOT / "results/e992c_nearrank_trsm192_tiling_74d6b9f3.json"
ORIGINAL = sub._rankdef_right_solve192
ROTATIONS = (17, 5907, 99173, 20260703)


@lru_cache(maxsize=None)
def kernel(rows: int):
    name = f"e992c_rankdef_trsm192_block16_rows{rows}"
    source = (
        sub._N160_FULL_CHOLESKY_SOURCE
        .replace("constexpr int N = 160;", "constexpr int N = 192;")
        .replace("right_trsm160_block16_rows32", name)
        .replace(
            "constexpr int ROWS = 32;\n    constexpr int PITCH = 33;",
            f"constexpr int ROWS = {rows};\n    constexpr int PITCH = {rows + 1};",
        )
    )
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source, name), name)


@torch.no_grad()
def solve(matrix: torch.Tensor, lower: torch.Tensor, rows_per_cta: int):
    output = torch.empty_like(matrix)
    rows = matrix.shape[1]
    kernel(rows_per_cta).launch(
        (matrix.shape[0], (rows + rows_per_cta - 1) // rows_per_cta, 1),
        (256, 1, 1),
        (matrix, lower, output, matrix.shape[0], rows),
        shared_mem=192 * (rows_per_cta + 1) * 4,
    )
    return output


@contextmanager
def patched(rows: int | None):
    sub._rankdef_right_solve192 = (
        ORIGINAL
        if rows is None
        else lambda matrix, lower: solve(matrix, lower, rows)
    )
    try:
        yield
    finally:
        sub._rankdef_right_solve192 = ORIGINAL


def matrix(rotation=None):
    declared = 770005 if rotation is None else _combine(770005, rotation)
    return generate_input(
        60, 1024, 0, benchmark_input_seed(declared), "nearrank"
    )


@torch.no_grad()
def parent(data, rows: int | None):
    with patched(rows):
        return sub.custom_kernel(data)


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


def measure(function, repeats=16):
    for _ in range(2):
        output = function()
        del output
    torch.cuda.synchronize()
    samples = [elapsed(function) for _ in range(repeats)]
    return {"median_ms": statistics.median(samples), "samples_ms": samples}


def paired(data, rows, pairs=24):
    functions = {
        "production": lambda: parent(data, None),
        "candidate": lambda: parent(data, rows),
    }
    for function in functions.values():
        output = function()
        del output
    torch.cuda.synchronize()
    samples = {name: [] for name in functions}
    savings = []
    for pair_index in range(pairs):
        order = tuple(functions) if pair_index % 2 == 0 else tuple(reversed(functions))
        local = {}
        for name in order:
            local[name] = elapsed(functions[name])
            samples[name].append(local[name])
        savings.append(local["production"] - local["candidate"])
    return {
        "median_ms": {
            name: statistics.median(values) for name, values in samples.items()
        },
        "median_paired_saving_ms": statistics.median(savings),
        "wins": sum(value > 0 for value in savings),
        "pairs": pairs,
        "samples_ms": samples,
        "paired_savings_ms": savings,
    }


@torch.no_grad()
def capture_calls(data):
    captures = []

    def wrapper(matrix, lower):
        captures.append((matrix.detach().clone(), lower.detach().clone()))
        return ORIGINAL(matrix, lower)

    sub._rankdef_right_solve192 = wrapper
    try:
        output = sub.custom_kernel(data)
        torch.cuda.synchronize()
    finally:
        sub._rankdef_right_solve192 = ORIGINAL
    checked = list(check_implementation(data, output))
    del output
    return captures, checked


@torch.no_grad()
def main():
    digest = hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()
    if digest != EXPECTED:
        raise RuntimeError(f"source drift: {digest}")
    data = matrix()
    captures, production_checker = capture_calls(data)
    shapes = [list(matrix.shape) for matrix, _ in captures]
    if len(captures) != 6:
        raise RuntimeError(f"unexpected TRSM schedule {shapes}")

    # Compile first, then stage-screen both batch populations.  Keep all six
    # calls in the weighted ledger; no CQR checkpoint is deleted.
    for rows in (48, 64, 96, 128):
        kernel(rows)
    torch.cuda.synchronize()
    stage = {}
    unique = {}
    for matrix_input, lower in captures:
        key = str(matrix_input.shape[0])
        if key in unique:
            continue
        reference = ORIGINAL(matrix_input, lower)
        entry = {
            "shape": list(matrix_input.shape),
            "production": measure(lambda m=matrix_input, l=lower: ORIGINAL(m, l), 12),
            "candidates": {},
        }
        for rows in (48, 64, 96, 128):
            output = solve(matrix_input, lower, rows)
            entry["candidates"][str(rows)] = {
                "bitwise": bool(torch.equal(reference, output)),
                "timing": measure(
                    lambda r=rows, m=matrix_input, l=lower: solve(m, l, r), 12
                ),
            }
            del output
        unique[key] = entry
    stage["unique_batches"] = unique
    multiplicity = {"240": 4, "120": 2}
    stage["six_call_estimate_ms"] = {}
    baseline_estimate = sum(
        multiplicity[key] * row["production"]["median_ms"]
        for key, row in unique.items()
    )
    for rows in (48, 64, 96, 128):
        candidate_estimate = sum(
            multiplicity[key]
            * row["candidates"][str(rows)]["timing"]["median_ms"]
            for key, row in unique.items()
        )
        stage["six_call_estimate_ms"][str(rows)] = {
            "production_ms": baseline_estimate,
            "candidate_ms": candidate_estimate,
            "saving_ms": baseline_estimate - candidate_estimate,
        }

    selected = max(
        (48, 64, 96, 128),
        key=lambda rows: stage["six_call_estimate_ms"][str(rows)]["saving_ms"],
    )
    output = parent(data, selected)
    selected_checker = list(check_implementation(data, output))
    del output
    parent_timing = (
        paired(data, selected)
        if selected_checker[0]
        and all(
            row["candidates"][str(selected)]["bitwise"]
            for row in unique.values()
        )
        else None
    )
    rotations = []
    if (
        parent_timing is not None
        and parent_timing["median_paired_saving_ms"] >= 0.30
        and parent_timing["wins"] >= 18
    ):
        for rotation in ROTATIONS:
            rotated = matrix(rotation)
            output = parent(rotated, selected)
            rotations.append(
                {
                    "global_seed": rotation,
                    "checker": list(check_implementation(rotated, output)),
                }
            )
            del rotated, output
    result = {
        "experiment": "E992c nearrank CQR192 TRSM tiling",
        "submission_sha256": digest,
        "production_checker": production_checker,
        "call_shapes": shapes,
        "stage": stage,
        "selected_rows": selected,
        "selected_checker": selected_checker,
        "parent_timing": parent_timing,
        "rotations": rotations,
        "decision": bool(
            parent_timing is not None
            and parent_timing["median_paired_saving_ms"] >= 0.30
            and parent_timing["wins"] >= 18
            and len(rotations) == len(ROTATIONS)
            and all(row["checker"][0] for row in rotations)
        ),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
