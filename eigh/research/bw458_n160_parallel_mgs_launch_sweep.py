"""BW458: launch/warp sweep for BW457's n160 two-color MGS.

Compare the only three non-overlapping warp mappings that fit the n160 solve:
256 threads / 8 warps / edge stride 16, 384 / 12 / 24, and 512 / 16 / 32.
All variants preserve the production reduction, Sturm iterations, inverse
iteration, compact-WY replay, and default CUDA queue.  ``submission.py`` is
never edited.
"""

from __future__ import annotations

import argparse
import contextlib
import functools
import json
import statistics
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Iterator

import torch

import submission as sub
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
DENSE_SPEC = ("dense512", 640, 512, 2, 1029, "dense")
MIXED_SPEC = ("mixed512", 640, 512, 2, 770001, "mixed")
ROTATION_GLOBAL_SEEDS = (1, 5907, 99173, 20260703)
ORIGINAL_LEAF = sub._e107_eigh160


@dataclass(frozen=True)
class Config:
    threads: int

    @property
    def warps(self) -> int:
        return self.threads // 32

    @property
    def stride(self) -> int:
        return 2 * self.warps

    @property
    def name(self) -> str:
        return f"t{self.threads}_w{self.warps}_s{self.stride}"


CONFIGS = tuple(Config(threads) for threads in (256, 384, 512))


@functools.cache
def solve_kernel(config: Config):
    name = f"bw458_n160_solve20_parallel_mgs_{config.name}"
    source = sub._e107_solve160_source().replace(
        sub._E107_SOLVE160_NAME, name
    )
    source = source.replace("step < 24", "step < 20")
    source = source.replace(
        "__launch_bounds__(384, 4)",
        f"__launch_bounds__({config.threads}, 4)",
    )
    source = sub._parallelize_n176_adjacent_mgs(source)
    if source.count("local_eigen += 16") != 1:
        raise RuntimeError("parallel MGS stride template changed")
    source = source.replace(
        "local_eigen += 16", f"local_eigen += {config.stride}", 1
    )
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source, name), name)


@torch.no_grad()
def candidate_leaf(data: torch.Tensor, config: Config):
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
    solve_kernel(config).launch(
        (batch * 2, 1, 1),
        (config.threads, 1, 1),
        (saved, diagonal, off_diagonal, vectors, values, timers),
        shared_mem=56 * 1024,
    )
    return sub._tensor_wy_backtransform_saved_(vectors, saved), values


@contextlib.contextmanager
def patched(config: Config, coverage: dict[str, int] | None = None) -> Iterator[None]:
    original = sub._e107_eigh160

    def replacement(data: torch.Tensor):
        if coverage is not None:
            coverage["n160_leaf_calls"] = coverage.get("n160_leaf_calls", 0) + 1
            coverage["n160_leaf_matrices"] = coverage.get("n160_leaf_matrices", 0) + data.shape[0]
        return candidate_leaf(data, config)

    sub._e107_eigh160 = replacement
    try:
        yield
    finally:
        sub._e107_eigh160 = original


def matrix_for(spec, declared_seed: int | None = None):
    _, batch, n, cond, base_seed, case = spec
    seed = base_seed if declared_seed is None else declared_seed
    return generate_input(batch, n, cond, benchmark_input_seed(seed), case)


@torch.no_grad()
def parent_call(
    matrix: torch.Tensor,
    config: Config | None,
    coverage: dict[str, int] | None = None,
):
    if config is None:
        return sub.custom_kernel(matrix)
    with patched(config, coverage):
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
    for function in (baseline, candidate, candidate, baseline):
        output = function()
        del output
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
def check_parent(matrix: torch.Tensor, config: Config) -> dict[str, Any]:
    try:
        output = parent_call(matrix, config)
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
    matrix = matrix_for(DENSE_SPEC)
    leaves = capture_leaf(matrix)
    production_leaf = ORIGINAL_LEAF(leaves)
    result: dict[str, Any] = {
        "device": torch.cuda.get_device_name(),
        "stream": {"current": current, "default": default},
        "captured_leaf_shape": list(leaves.shape),
        "configs": {},
        "rotations": [],
        "mixed512": None,
        "submission_modified": False,
    }
    for config in CONFIGS:
        candidate_output = candidate_leaf(leaves, config)
        torch.cuda.synchronize()
        leaf_row = {
            "config": {
                **asdict(config),
                "warps": config.warps,
                "stride": config.stride,
            },
            "value_max_abs_diff": float(
                (candidate_output[1] - production_leaf[1]).abs().amax().item()
            ),
            "abs_vector_max_abs_diff": float(
                (candidate_output[0].abs() - production_leaf[0].abs()).abs().amax().item()
            ),
            "timing": paired(
                lambda: ORIGINAL_LEAF(leaves),
                lambda config=config: candidate_leaf(leaves, config),
                leaf_pairs,
            ),
        }
        checker = check_parent(matrix, config)
        parent_timing = paired(
            lambda: parent_call(matrix, None),
            lambda config=config: parent_call(matrix, config),
            pairs,
        )
        result["configs"][config.name] = {
            "leaf": leaf_row,
            "checker": checker,
            "parent_timing": parent_timing,
        }
        print(config.name, checker["passed"], leaf_row["timing"], parent_timing, flush=True)
        del candidate_output

    valid = [
        (config, result["configs"][config.name])
        for config in CONFIGS
        if result["configs"][config.name]["checker"]["passed"]
    ]
    # Each configuration is paired against a fresh production baseline; use
    # the paired ratio rather than absolute medians across sequential sweeps,
    # which are sensitive to clock-state drift.
    winner, winner_row = max(
        valid, key=lambda item: item[1]["parent_timing"]["speedup"]
    )
    result["winner"] = winner.name
    for global_seed in ROTATION_GLOBAL_SEEDS:
        declared = _combine(DENSE_SPEC[4], global_seed)
        local = matrix_for(DENSE_SPEC, declared)
        checked = check_parent(local, winner)
        result["rotations"].append(
            {
                "global_seed": global_seed,
                "declared_seed": declared,
                "actual_seed": benchmark_input_seed(declared),
                "checker": checked,
            }
        )
        print("rotation", winner.name, global_seed, checked["passed"], flush=True)
        del local

    # Quantify mixed512 when BW457's 384-thread schedule remains the winner.
    if winner.threads == 384:
        mixed = matrix_for(MIXED_SPEC)
        coverage: dict[str, int] = {}
        output = parent_call(mixed, winner, coverage)
        good, message = check_implementation(mixed, output)
        mixed_row: dict[str, Any] = {
            "coverage": coverage,
            "checker": {"passed": bool(good), "message": message},
        }
        if coverage.get("n160_leaf_calls", 0):
            mixed_row["timing"] = paired(
                lambda: parent_call(mixed, None),
                lambda: parent_call(mixed, winner),
                pairs,
            )
        else:
            mixed_row["timing"] = "unaffected: no n160 leaf calls"
        result["mixed512"] = mixed_row
        del mixed, output

    rotations_good = all(row["checker"]["passed"] for row in result["rotations"])
    if winner.threads == 384 and rotations_good:
        result["decision"] = (
            "retain integrated t384_w12_s24; no launch-width change"
        )
    elif rotations_good and winner_row["parent_timing"]["speedup"] >= 1.005:
        result["decision"] = f"promote {winner.name}"
    else:
        result["decision"] = (
            "close alternatives: winner failed rotations or half-percent parent gate"
        )
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pairs", type=int, default=11)
    parser.add_argument("--leaf-pairs", type=int, default=9)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "results" / "bw458_n160_parallel_mgs_launch_sweep.json",
    )
    args = parser.parse_args()
    if args.pairs < 7 or args.leaf_pairs < 7:
        raise ValueError("BW458 requires at least seven pairs")
    result = evaluate(args.pairs, args.leaf_pairs)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"winner": result["winner"], "mixed512": result["mixed512"], "decision": result["decision"]}, indent=2))
    print(f"wrote {args.output}", flush=True)


if __name__ == "__main__":
    main()
