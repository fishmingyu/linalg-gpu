"""E1688: extend E1669's actual diamond pipeline beyond column 510."""

from __future__ import annotations

from contextlib import contextmanager
import functools
import hashlib
import json
from pathlib import Path
import statistics

import torch

import submission as sub
from reference import check_implementation
from research import e1670_b32_reader_scoped_acquire as base
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "3038f555e1a1dadd3de30b842d93af3f47249cb66e3183c5ec0519f3b08534b3"
OUTPUT = ROOT / "results/e1688_b32_extended_diamond_boundary.json"
BOUNDARIES = (990, 1022)
ORIGINAL = sub._e549_band32_to_tridiagonal_n1024


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def names(boundary):
    return (
        f"e1688_b32_main_b{boundary}",
        f"e1688_b32_mirror_b{boundary}",
        f"e1688_b32_tail_b{boundary}",
    )


def main_source(boundary):
    name = names(boundary)[0]
    source = sub._e1208_b32_main_source().replace(
        sub._E1208_B32_MAIN_NAME, name, 1
    )
    current = sub._E1208_B32_BOUNDARY
    loop = f"for (int output_column = 0; output_column < {current}; ++output_column)"
    predicate = f"&& output_column + 1 < {current};"
    if source.count(loop) != 1 or source.count(predicate) != 1:
        raise RuntimeError("E1688 main boundary anchor changed")
    source = source.replace(
        loop,
        f"for (int output_column = 0; output_column < {boundary}; ++output_column)",
        1,
    ).replace(predicate, f"&& output_column + 1 < {boundary};", 1)
    declaration = 'extern "C" __global__ __cluster_dims__(4, 1, 1) void '
    bounded = (
        'extern "C" __global__ __launch_bounds__(1024, 1) '
        '__cluster_dims__(4, 1, 1) void '
    )
    if source.count(declaration) != 1:
        raise RuntimeError("E1688 launch-bounds anchor changed")
    return source.replace(declaration, bounded, 1)


def mirror_source(boundary):
    name = names(boundary)[1]
    source = sub._E1208_B32_MIRROR_SOURCE.replace(
        sub._E1208_B32_MIRROR_NAME, name, 1
    )
    constant = f"constexpr int BEGIN = {sub._E1208_B32_BOUNDARY};"
    if source.count(constant) != 1:
        raise RuntimeError("E1688 mirror boundary anchor changed")
    return source.replace(constant, f"constexpr int BEGIN = {boundary};", 1)


def tail_source(boundary):
    name = names(boundary)[2]
    source = sub._e1208_b32_tail_source().replace(
        sub._E1208_B32_TAIL_NAME, name, 1
    )
    current = sub._E1208_B32_BOUNDARY
    loop = f"for (int output_column = {current}; output_column < n - 2; ++output_column)"
    predicate = f"output_column > {current}"
    if source.count(loop) != 1 or source.count(predicate) != 1:
        raise RuntimeError("E1688 tail boundary anchor changed")
    return source.replace(
        loop,
        f"for (int output_column = {boundary}; output_column < n - 2; ++output_column)",
        1,
    ).replace(predicate, f"output_column > {boundary}", 1)


@functools.cache
def kernels(boundary):
    main_name, mirror_name, tail_name = names(boundary)
    return (
        sub.CUDAKernel(sub._fast_nvrtc_compile(main_source(boundary), main_name), main_name),
        sub.CUDAKernel(
            sub._fast_nvrtc_compile(mirror_source(boundary), mirror_name), mirror_name
        ),
        sub.CUDAKernel(sub._fast_nvrtc_compile(tail_source(boundary), tail_name), tail_name),
    )


@torch.no_grad()
def chase(matrix, boundary):
    main, mirror, tail = kernels(boundary)
    output = matrix
    reflectors = base.storage(matrix)
    main.launch((matrix.shape[0] * 4, 1, 1), (1024, 1, 1), (output, reflectors))
    tiles = (1024 - boundary + 31) // 32
    mirror.launch(
        (matrix.shape[0], tiles, tiles), (32, 8, 1), (output, matrix.shape[0])
    )
    tail.launch(
        (matrix.shape[0] * 4, 1, 1), (1024, 1, 1), (output, reflectors)
    )
    return output, reflectors


@contextmanager
def patched(boundary):
    sub._e549_band32_to_tridiagonal_n1024 = (
        (lambda matrix: chase(matrix, boundary)) if boundary else ORIGINAL
    )
    try:
        yield
    finally:
        sub._e549_band32_to_tridiagonal_n1024 = ORIGINAL


def parent(data, boundary):
    with patched(boundary):
        return sub.custom_kernel(data)


def elapsed(function):
    clear_l2_cache()
    begin, end = torch.cuda.Event(True), torch.cuda.Event(True)
    begin.record(); output = function(); end.record(); end.synchronize()
    value = float(begin.elapsed_time(end)); del output
    return value


def paired(production, candidate, pairs=16):
    production(); candidate(); torch.cuda.synchronize()
    samples = {"production": [], "candidate": []}; savings = []
    for pair in range(pairs):
        order = (("production", production), ("candidate", candidate))
        if pair & 1: order = tuple(reversed(order))
        local = {}
        for label, function in order:
            local[label] = elapsed(function); samples[label].append(local[label])
        savings.append(local["production"] - local["candidate"])
    return {
        "production_median_ms": statistics.median(samples["production"]),
        "candidate_median_ms": statistics.median(samples["candidate"]),
        "paired_saving_median_ms": statistics.median(savings),
        "candidate_faster_pairs": sum(value > 0 for value in savings),
        "pairs": pairs,
        "samples_ms": samples,
        "paired_savings_ms": savings,
    }


@torch.no_grad()
def main():
    if digest() != EXPECTED: raise RuntimeError(f"source drift: {digest()}")
    band = base.assets.common_band()
    data = base.matrix_for()
    rows = []
    for boundary in BOUNDARIES:
        output = parent(data, boundary)
        checker = list(check_implementation(data, output))
        timing = None
        if checker[0]:
            timing = paired(
                lambda: ORIGINAL(band.clone()),
                lambda boundary=boundary: chase(band.clone(), boundary),
            )
        row = {"boundary": boundary, "checker": checker, "stage_ab": timing}
        rows.append(row); print(row, flush=True)
    passing = [row for row in rows if row["stage_ab"] is not None]
    best = max(
        passing,
        key=lambda row: row["stage_ab"]["paired_saving_median_ms"],
        default=None,
    )
    parent_ab = None
    if best and best["stage_ab"]["paired_saving_median_ms"] >= 0.04:
        parent_ab = paired(
            lambda: parent(data, None),
            lambda: parent(data, best["boundary"]),
            pairs=24,
        )
    result = {
        "experiment": "E1688 B32 extended diamond boundary",
        "submission_sha256": digest(),
        "default_queue_only": True,
        "rows": rows,
        "best_boundary": best["boundary"] if best else None,
        "best_parent_ab": parent_ab,
        "decision": (
            "CONTINUE"
            if parent_ab is not None
            and parent_ab["paired_saving_median_ms"] >= 0.04
            else "NO_GO"
        ),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__": main()
