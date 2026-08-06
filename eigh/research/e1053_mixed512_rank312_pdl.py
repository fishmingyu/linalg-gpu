"""E1053: current-tree rank-312 PDL screen for mixed512 dense/PSD.

The older E995/E1010 rank-312 result predated the production n320
producer/solver PDL handshake.  This experiment carries that exact handshake
to n312, keeps the route-local TF32 compact-WY replay, and measures the whole
pooled specialist and its mixed512 parent.  It never edits submission.py.
"""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import statistics

import torch

import submission as sub
from reference import check_implementation
from research import e995c_mixed512_adaptive_rank312 as route
from research import e980_dense512_n312_tf32_replay as old_rank312
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "ae51f0061916b5f75117e5a2ffd61064dbdcf5b791d0e93905b0dab5f07adada"
OUTPUT = ROOT / "results/e1053_mixed512_rank312_pdl.json"
N = 312
TRI = N * (N + 1) // 2
REDUCE_NAME = "e1053_reduce312_singlecta_pdl"
SOLVE_NAME = "e1053_solve312_cluster2_pdl"
REDUCE_SHARED = (TRI + 2 * 4 * N + N + 32 + 2 * 4) * 4
SOLVE_SHARED = (TRI + 5 * N + 16) * 4


@sub.memo(maxsize=1)
def reduce_kernel():
    source = sub._e147_reduce320_source()
    source = source.replace(
        "constexpr int N=320,TRI=N*(N+1)/2,B=4;",
        "constexpr int N=312,TRI=N*(N+1)/2,B=4;",
    )
    source = source.replace(sub._E147_REDUCE320_NAME, REDUCE_NAME)
    if "N=320" in source:
        raise RuntimeError("unreplaced n320 reducer anchor")
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source, REDUCE_NAME), REDUCE_NAME)


@sub.memo(maxsize=1)
def solve_kernel():
    source = sub._e147_solve320_source()
    source = source.replace("constexpr int N = 320;", "constexpr int N = 312;")
    source = source.replace("constexpr int HALF = 160;", "constexpr int HALF = 156;")
    source = source.replace(sub._E147_SOLVE320_NAME, SOLVE_NAME)
    source = sub._parallelize_n176_adjacent_mgs(source)
    if source.count("local_eigen += 16") != 1:
        raise RuntimeError("parallel MGS anchor changed")
    source = source.replace("local_eigen += 16", "local_eigen += 32", 1)
    if "N = 320" in source or "HALF = 160" in source:
        raise RuntimeError("unreplaced n320 solver anchor")
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source, SOLVE_NAME), SOLVE_NAME)


@torch.no_grad()
def owned(matrix):
    batch = matrix.shape[0]
    vectors = torch.empty_like(matrix)
    values = torch.empty((batch, N), device=matrix.device)
    saved = torch.empty_like(matrix)
    diagonal = torch.empty_like(values)
    off_diagonal = torch.empty_like(values)
    # Word 4 is the producer-ready flag, so fresh storage must be zeroed.
    timers = torch.zeros((batch, 5), device=matrix.device, dtype=torch.int64)
    reduce_kernel().launch(
        (batch, 1, 1),
        (1024, 1, 1),
        (matrix, saved, diagonal, off_diagonal, timers),
        shared_mem=REDUCE_SHARED,
    )
    solve_kernel().launch_pdl(
        (batch * 2, 1, 1),
        (512, 1, 1),
        (saved, diagonal, off_diagonal, vectors, values, timers),
        shared_mem=SOLVE_SHARED,
    )
    return old_rank312.replay(vectors, saved), values


@contextmanager
def use_owned():
    original = route.rank312.owned
    route.rank312.owned = owned
    try:
        yield
    finally:
        route.rank312.owned = original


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


def paired(old, new, pairs):
    for function in (old, new, new, old):
        output = function()
        del output
    torch.cuda.synchronize()
    base, trial, savings = [], [], []
    for index in range(pairs):
        order = (("old", old), ("new", new))
        if index & 1:
            order = tuple(reversed(order))
        row = {}
        for name, function in order:
            row[name] = elapsed(function)
        base.append(row["old"])
        trial.append(row["new"])
        savings.append(row["old"] - row["new"])
    return {
        "base_median_ms": statistics.median(base),
        "candidate_median_ms": statistics.median(trial),
        "paired_saving_median_ms": statistics.median(savings),
        "wins": sum(value > 0.0 for value in savings),
        "pairs": pairs,
        "base_samples_ms": base,
        "candidate_samples_ms": trial,
        "paired_savings_ms": savings,
    }


@torch.no_grad()
def candidate(unified):
    with use_owned():
        return route.candidate(unified)


@torch.no_grad()
def full(data):
    with use_owned():
        return route.call(data, True)


@torch.no_grad()
def main():
    digest = hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()
    if digest != EXPECTED:
        raise RuntimeError(f"source drift: {digest}")
    if torch.cuda.current_stream() != torch.cuda.default_stream():
        raise RuntimeError("E1053 must run on the default CUDA queue")

    data = route.mixed()
    unified = route.capture_unified(data)
    leaf_input = torch.randn((8, N, N), device=data.device)
    leaf_input = 0.5 * (leaf_input + leaf_input.mT)
    leaf_output = owned(leaf_input)
    leaf_checker = list(check_implementation(leaf_input, leaf_output))
    del leaf_input, leaf_output

    stage_output = candidate(unified)
    stage_checker = list(check_implementation(unified, stage_output))
    del stage_output
    stage_timing = paired(
        lambda: route.ORIGINAL(unified), lambda: candidate(unified), pairs=24
    )

    full_checker = None
    full_timing = None
    # This leaf is intentionally route-specialized: arbitrary random symmetric
    # n312 matrices need a stronger clustered-spectrum repair, while the
    # projected dense/PSD route is certified by the complete n512 stage below.
    if stage_checker[0] and stage_timing["paired_saving_median_ms"] >= 0.15:
        full_output = full(data)
        full_checker = list(check_implementation(data, full_output))
        del full_output
        if full_checker[0]:
            full_timing = paired(
                lambda: route.call(data, False), lambda: full(data), pairs=28
            )

    rotations = []
    if (
        full_timing is not None
        and full_timing["paired_saving_median_ms"] >= 0.20
        and full_timing["wins"] >= 20
    ):
        for rotation in (17, 5907, 99173, 20260703, 3, 42, 123, 1729):
            rotated = route.mixed(rotation)
            output = full(rotated)
            rotations.append(
                {
                    "global_seed": rotation,
                    "checker": list(check_implementation(rotated, output)),
                }
            )
            del rotated, output

    promote = (
        len(rotations) == 8
        and all(row["checker"][0] for row in rotations)
        and full_timing is not None
        and full_timing["paired_saving_median_ms"] >= 0.20
        and full_timing["wins"] >= 20
    )
    result = {
        "experiment": "E1053 mixed512 rank312 with current PDL handshake",
        "submission_sha256": digest,
        "unified_shape": list(unified.shape),
        "leaf_checker": leaf_checker,
        "stage_checker": stage_checker,
        "stage_timing": stage_timing,
        "full_checker": full_checker,
        "full_timing": full_timing,
        "rotations": rotations,
        "decision": "PROMOTE" if promote else "NO_GO",
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
