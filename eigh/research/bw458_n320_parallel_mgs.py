"""BW458: extend BW457 two-color adjacent MGS to the n320 leaf.

The mixed512 dense subgroup solves 248 projected n320 leaves.  Its E147 solve
is derived from the old ordered-MGS n160 source, while n96, n128, n160, and
n176 already use warp-parallel two-color repair.  This research-only test
changes only E147's adjacent repair, uses the default CUDA queue, and does not
edit ``submission.py``.
"""

from __future__ import annotations

import argparse
import contextlib
import functools
import json
import statistics
from pathlib import Path
from typing import Any, Iterator

import torch

import submission as sub
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
SPEC = ("mixed512", 640, 512, 2, 770001, "mixed")
ROTATION_GLOBAL_SEEDS = (17, 5907, 99173, 20260703)
NAME = "bw458_n320_solve23_parallel_mgs16"
ORIGINAL_LEAF = sub.owned_eigh_n320


@functools.cache
def solve_kernel():
    source = sub._e147_solve320_source().replace(
        sub._E147_SOLVE320_NAME, NAME
    )
    source = sub._parallelize_n176_adjacent_mgs(source)
    # E147 launches 512 threads (16 warps) per cluster rank.  Each parity
    # therefore advances by 32 path edges, twice n176's eight-warp stride.
    if source.count("local_eigen += 16") != 1:
        raise RuntimeError("parallel MGS stride template changed")
    source = source.replace("local_eigen += 16", "local_eigen += 32", 1)
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source, NAME), NAME)


@torch.no_grad()
def candidate_leaf(matrix: torch.Tensor):
    batch = matrix.shape[0]
    vectors = torch.empty_like(matrix)
    values = torch.empty((batch, 320), device=matrix.device)
    saved = torch.empty_like(matrix)
    diagonal = torch.empty_like(values)
    off_diagonal = torch.empty_like(values)
    timers = torch.empty((batch, 5), device=matrix.device, dtype=torch.int64)
    sub._e147_reduce320_kernel().launch(
        (batch, 1, 1),
        (1024, 1, 1),
        (matrix, saved, diagonal, off_diagonal, timers),
        shared_mem=sub._E147_REDUCE320_SHARED_BYTES,
    )
    solve_kernel().launch(
        (batch * 2, 1, 1),
        (512, 1, 1),
        (saved, diagonal, off_diagonal, vectors, values, timers),
        shared_mem=sub._E147_SOLVE320_SHARED_BYTES,
    )
    return sub._tensor_wy_backtransform_saved_(vectors, saved), values


@contextlib.contextmanager
def patched() -> Iterator[None]:
    original = sub.owned_eigh_n320
    sub.owned_eigh_n320 = candidate_leaf
    try:
        yield
    finally:
        sub.owned_eigh_n320 = original


def matrix_for(declared_seed: int = SPEC[4]):
    _, batch, n, cond, _, case = SPEC
    return generate_input(
        batch, n, cond, benchmark_input_seed(declared_seed), case
    )


@torch.no_grad()
def parent_call(matrix: torch.Tensor, candidate: bool):
    if not candidate:
        return sub.custom_kernel(matrix)
    with patched():
        return sub.custom_kernel(matrix)


def elapsed(function) -> float:
    clear_l2_cache()
    begin = torch.cuda.Event(True)
    end = torch.cuda.Event(True)
    begin.record()
    output = function()
    end.record()
    end.synchronize()
    duration = begin.elapsed_time(end)
    del output
    return duration


@torch.no_grad()
def paired(baseline, candidate, pairs: int) -> dict[str, Any]:
    baseline()
    candidate()
    baseline()
    candidate()
    torch.cuda.synchronize()
    samples = {"production": [], "candidate": []}
    deltas = []
    for pair in range(pairs):
        order = (("production", baseline), ("candidate", candidate))
        if pair % 2:
            order = tuple(reversed(order))
        local = {}
        for name, function in order:
            sample = elapsed(function)
            samples[name].append(sample)
            local[name] = sample
        deltas.append(local["candidate"] - local["production"])
        print(pair, local, flush=True)
    production = statistics.median(samples["production"])
    candidate_time = statistics.median(samples["candidate"])
    return {
        "production_median_ms": production,
        "candidate_median_ms": candidate_time,
        "speedup": production / candidate_time,
        "reduction_percent": 100.0 * (1.0 - candidate_time / production),
        "median_paired_delta_ms": statistics.median(deltas),
        "faster_pairs": sum(delta < 0 for delta in deltas),
        "samples_ms": samples,
        "cold_l2_each_call": True,
    }


@torch.no_grad()
def capture_leaf(matrix: torch.Tensor):
    captured = {}
    original = sub.owned_eigh_n320

    def wrapper(data: torch.Tensor):
        captured["leaves"] = data.clone()
        return original(data)

    sub.owned_eigh_n320 = wrapper
    try:
        sub.custom_kernel(matrix)
        torch.cuda.synchronize()
    finally:
        sub.owned_eigh_n320 = original
    if "leaves" not in captured:
        raise RuntimeError("mixed512 did not call the n320 leaf")
    return captured["leaves"]


@torch.no_grad()
def check_parent(matrix: torch.Tensor) -> dict[str, Any]:
    try:
        output = parent_call(matrix, True)
        good, message = check_implementation(matrix, output)
        return {"passed": bool(good), "message": message, "error": None}
    except Exception as error:
        return {"passed": False, "message": "candidate raised", "error": repr(error)}


@torch.no_grad()
def evaluate(pairs: int, leaf_pairs: int) -> dict[str, Any]:
    current = int(torch.cuda.current_stream().cuda_stream)
    default = int(torch.cuda.default_stream().cuda_stream)
    if current != default:
        raise RuntimeError("BW458 requires the default CUDA stream")
    matrix = matrix_for()
    leaves = capture_leaf(matrix)
    candidate_output = candidate_leaf(leaves)
    production_output = ORIGINAL_LEAF(leaves)
    torch.cuda.synchronize()
    result: dict[str, Any] = {
        "device": torch.cuda.get_device_name(),
        "stream": {"current": current, "default": default},
        "candidate": "n320_two_color_parallel_adjacent_mgs_16warps",
        "captured_leaf_shape": list(leaves.shape),
        "leaf_value_max_abs_diff": float(
            (candidate_output[1] - production_output[1]).abs().amax()
        ),
        "leaf_vector_abs_max_diff": float(
            (candidate_output[0].abs() - production_output[0].abs()).abs().amax()
        ),
        "leaf_timing": paired(
            lambda: ORIGINAL_LEAF(leaves),
            lambda: candidate_leaf(leaves),
            leaf_pairs,
        ),
        "checker": check_parent(matrix),
        "parent_timing": paired(
            lambda: parent_call(matrix, False),
            lambda: parent_call(matrix, True),
            pairs,
        ),
        "rotations": [],
        "submission_modified": False,
    }
    del leaves, candidate_output, production_output
    for global_seed in ROTATION_GLOBAL_SEEDS:
        declared = _combine(SPEC[4], global_seed)
        local = matrix_for(declared)
        checked = check_parent(local)
        result["rotations"].append(
            {
                "global_seed": global_seed,
                "declared_seed": declared,
                "actual_seed": benchmark_input_seed(declared),
                "checker": checked,
            }
        )
        print("rotation", global_seed, checked["passed"], flush=True)
        del local
    result["decision"] = (
        "promote for integration audit"
        if result["checker"]["passed"]
        and all(row["checker"]["passed"] for row in result["rotations"])
        and result["parent_timing"]["speedup"] >= 1.005
        else "close: checker or half-percent parent gate failed"
    )
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pairs", type=int, default=15)
    parser.add_argument("--leaf-pairs", type=int, default=11)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "results" / "bw458_n320_parallel_mgs.json",
    )
    args = parser.parse_args()
    result = evaluate(args.pairs, args.leaf_pairs)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(
        json.dumps(
            {
                "decision": result["decision"],
                "leaf": result["leaf_timing"],
                "parent": result["parent_timing"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
