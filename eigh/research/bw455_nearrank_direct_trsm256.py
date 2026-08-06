"""BW455: direct owned n256 RHS TRSM in the nearrank1024 CQR path.

Generic rank-256 CholeskyQR currently builds a block inverse of the backend
POTRF output and multiplies the tall RHS by that inverse.  The production
dense path already has a default-stream WMMA kernel that directly computes
``X @ L^-T`` from the same dense lower triangle.  This research-only adapter
uses that direct solve for rank 256 and leaves all other ranks unchanged.
"""

from __future__ import annotations

import argparse
import contextlib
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
SPEC = ("nearrank1024", 60, 1024, 0, 770005, "nearrank")
ROTATION_GLOBAL_SEEDS = (1, 5907, 99173, 20260703)
ORIGINAL_SOLVE = sub.block_inverse_triangular_solve


@torch.no_grad()
def direct_rank256_solve(
    matrix: torch.Tensor, lower: torch.Tensor, *, precision: str = "highest"
) -> torch.Tensor:
    if matrix.shape[-1] != 256:
        return ORIGINAL_SOLVE(matrix, lower, precision=precision)
    rows = matrix.shape[1]
    return sub._e084_trsm256_tensor_strided(
        matrix,
        lower,
        source_rows=rows,
        source_columns=256,
        row_offset=0,
        column_offset=0,
        rows=rows,
    )


@contextlib.contextmanager
def patched() -> Iterator[None]:
    original = sub.block_inverse_triangular_solve
    sub.block_inverse_triangular_solve = direct_rank256_solve
    try:
        yield
    finally:
        sub.block_inverse_triangular_solve = original


def matrix_for(declared_seed: int = SPEC[4]) -> torch.Tensor:
    _, batch, n, cond, _, case = SPEC
    return generate_input(batch, n, cond, benchmark_input_seed(declared_seed), case)


@torch.no_grad()
def call(matrix: torch.Tensor, candidate: bool):
    if not candidate:
        return sub.custom_kernel(matrix)
    with patched():
        return sub.custom_kernel(matrix)


def elapsed(matrix: torch.Tensor, candidate: bool) -> float:
    clear_l2_cache()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    output = call(matrix, candidate)
    end.record()
    end.synchronize()
    duration = start.elapsed_time(end)
    del output
    return duration


@torch.no_grad()
def checker(matrix: torch.Tensor) -> dict[str, Any]:
    try:
        output = call(matrix, True)
        good, message = check_implementation(matrix, output)
        return {"passed": bool(good), "message": message, "error": None}
    except Exception as error:
        return {"passed": False, "message": "candidate raised", "error": repr(error)}


@torch.no_grad()
def paired(matrix: torch.Tensor, pairs: int) -> dict[str, Any]:
    call(matrix, False)
    call(matrix, True)
    torch.cuda.synchronize()
    samples = {"production": [], "candidate": []}
    deltas = []
    for pair in range(pairs):
        order = (False, True) if pair % 2 == 0 else (True, False)
        local = {}
        for candidate in order:
            name = "candidate" if candidate else "production"
            sample = elapsed(matrix, candidate)
            samples[name].append(sample)
            local[name] = sample
        deltas.append(local["candidate"] - local["production"])
        print(pair, local, flush=True)
    baseline = statistics.median(samples["production"])
    candidate = statistics.median(samples["candidate"])
    return {
        "production_median_ms": baseline,
        "candidate_median_ms": candidate,
        "speedup": baseline / candidate,
        "reduction_percent": 100.0 * (1.0 - candidate / baseline),
        "median_paired_delta_ms": statistics.median(deltas),
        "faster_pairs": sum(delta < 0.0 for delta in deltas),
        "samples_ms": samples,
        "cold_l2_each_call": True,
    }


@torch.no_grad()
def evaluate(pairs: int) -> dict[str, Any]:
    current = int(torch.cuda.current_stream().cuda_stream)
    default = int(torch.cuda.default_stream().cuda_stream)
    if current != default:
        raise RuntimeError("BW455 requires the default CUDA stream")
    matrix = matrix_for()
    result: dict[str, Any] = {
        "device": torch.cuda.get_device_name(),
        "stream": {"current": current, "default": default},
        "candidate": "direct_owned_wmma_rank256_rhs_trsm",
        "actual_seed": benchmark_input_seed(SPEC[4]),
        "checker": checker(matrix),
        "timing": paired(matrix, pairs),
        "rotations": [],
        "submission_modified": False,
    }
    print("actual checker", result["checker"], flush=True)
    for global_seed in ROTATION_GLOBAL_SEEDS:
        declared = _combine(SPEC[4], global_seed)
        local = matrix_for(declared)
        checked = checker(local)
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
        and result["timing"]["speedup"] >= 1.01
        else "close: checker or one-percent parent gate failed"
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pairs", type=int, default=15)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "results" / "bw455_nearrank_direct_trsm256.json",
    )
    args = parser.parse_args()
    if args.pairs < 7:
        raise ValueError("BW455 requires at least seven cold pairs")
    result = evaluate(args.pairs)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"decision": result["decision"], "timing": result["timing"]}, indent=2))
    print(f"wrote {args.output}", flush=True)


if __name__ == "__main__":
    main()
