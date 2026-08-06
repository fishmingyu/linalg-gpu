"""BW457: two-color warp-parallel adjacent MGS in the dense512 n160 leaf.

The n160 tridiagonal solve still repairs close adjacent eigenvectors one pair
at a time, with two CTA barriers for every accepted gap.  The validated n128
and n176 solvers already color this path graph with two parities and assign
independent pairs to warps.  This research-only candidate applies the same
mapping to n160's 12-warp CTA.  Reduction, 20-step Sturm schedule, inverse
iteration, compact-WY replay, and the parent DAG are unchanged.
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
SPEC = ("dense512", 640, 512, 2, 1029, "dense")
ROTATION_GLOBAL_SEEDS = (1, 5907, 99173, 20260703)
NAME = "bw457_n160_solve20_parallel_mgs12"
ORIGINAL_LEAF = sub._e107_eigh160


@functools.cache
def solve_kernel():
    source = sub._e107_solve160_source().replace(
        sub._E107_SOLVE160_NAME, NAME
    )
    source = source.replace("step < 24", "step < 20")
    source = sub._parallelize_n176_adjacent_mgs(source)
    # n160 launches 384 threads (12 warps), not n176's 256 threads.  Each
    # parity therefore owns 12 disjoint path edges before the next wave.
    if source.count("local_eigen += 16") != 1:
        raise RuntimeError("parallel MGS stride template changed")
    source = source.replace("local_eigen += 16", "local_eigen += 24", 1)
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source, NAME), NAME)


@torch.no_grad()
def candidate_leaf(data: torch.Tensor):
    batch = data.shape[0]
    vectors = torch.empty_like(data)
    values = torch.empty(data.shape[:-1], device=data.device)
    saved = torch.empty_like(data)
    timers = torch.empty((batch, 5), device=data.device, dtype=torch.int64)
    diagonal = torch.empty_like(values)
    off_diagonal = torch.empty_like(values)
    sub._e102_reduce160_kernel().launch(
        (batch, 1, 1),
        (512, 1, 1),
        (data, saved, diagonal, off_diagonal, timers),
        shared_mem=56 * 1024,
    )
    solve_kernel().launch(
        (batch * 2, 1, 1),
        (384, 1, 1),
        (saved, diagonal, off_diagonal, vectors, values, timers),
        shared_mem=56 * 1024,
    )
    return sub._tensor_wy_backtransform_saved_(vectors, saved), values


@contextlib.contextmanager
def patched() -> Iterator[None]:
    original = sub._e107_eigh160
    sub._e107_eigh160 = candidate_leaf
    try:
        yield
    finally:
        sub._e107_eigh160 = original


def matrix_for(declared_seed: int = SPEC[4]):
    _, batch, n, cond, _, case = SPEC
    return generate_input(batch, n, cond, benchmark_input_seed(declared_seed), case)


@torch.no_grad()
def parent_call(matrix: torch.Tensor, candidate: bool):
    if not candidate:
        return sub.custom_kernel(matrix)
    with patched():
        return sub.custom_kernel(matrix)


def elapsed(function) -> float:
    clear_l2_cache()
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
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
        "faster_pairs": sum(delta < 0.0 for delta in deltas),
        "samples_ms": samples,
        "cold_l2_each_call": True,
    }


@torch.no_grad()
def capture_leaf(matrix: torch.Tensor) -> torch.Tensor:
    captured = {}
    original = sub._e107_eigh160

    def wrapper(data: torch.Tensor):
        captured["leaves"] = data.clone()
        return original(data)

    sub._e107_eigh160 = wrapper
    try:
        sub.custom_kernel(matrix)
        torch.cuda.synchronize()
    finally:
        sub._e107_eigh160 = original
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
        raise RuntimeError("BW457 requires the default CUDA stream")
    matrix = matrix_for()
    leaves = capture_leaf(matrix)
    candidate_output = candidate_leaf(leaves)
    production_output = ORIGINAL_LEAF(leaves)
    torch.cuda.synchronize()
    result: dict[str, Any] = {
        "device": torch.cuda.get_device_name(),
        "stream": {"current": current, "default": default},
        "candidate": "n160_two_color_parallel_adjacent_mgs_12warps",
        "captured_leaf_shape": list(leaves.shape),
        "leaf_value_max_abs_diff": float(
            (candidate_output[1] - production_output[1]).abs().amax().item()
        ),
        "leaf_vector_max_abs_diff": float(
            (candidate_output[0].abs() - production_output[0].abs()).abs().amax().item()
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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pairs", type=int, default=15)
    parser.add_argument("--leaf-pairs", type=int, default=11)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "results" / "bw457_n160_parallel_mgs.json",
    )
    args = parser.parse_args()
    result = evaluate(args.pairs, args.leaf_pairs)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"decision": result["decision"], "leaf": result["leaf_timing"], "parent": result["parent_timing"]}, indent=2))
    print(f"wrote {args.output}", flush=True)


if __name__ == "__main__":
    main()
