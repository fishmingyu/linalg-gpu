"""Force-test compact-WY TF32 under existing parent Newton/repair stages."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics
import time

import torch

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.bw416_triton_sm100_resource_sweep import capture_replays
from research.bw420_compact_wy_sm100_precision import (
    orthogonality_metrics,
    patched_precisions,
    replay,
)
from utils import clear_l2_cache


TF32_MODE = 2


def parent_call(data: torch.Tensor, precision_by_n: dict[int, int] | None):
    if precision_by_n is None:
        return sub.custom_kernel(data)
    with patched_precisions(precision_by_n):
        return sub.custom_kernel(data)


def timed(function, repeats: int, warmup: int = 2) -> dict:
    for _ in range(warmup):
        output = function()
        del output
    torch.cuda.synchronize()
    samples = []
    for _ in range(repeats):
        clear_l2_cache()
        begin = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        begin.record()
        output = function()
        end.record()
        end.synchronize()
        samples.append(begin.elapsed_time(end))
        del output
    return {
        "median_ms": statistics.median(samples),
        "minimum_ms": min(samples),
        "mean_ms": statistics.mean(samples),
        "samples_ms": samples,
    }


def paired_parent(
    data: torch.Tensor,
    precision_by_n: dict[int, int],
    pairs: int,
) -> dict:
    for config in (None, precision_by_n, precision_by_n, None):
        output = parent_call(data, config)
        del output
    torch.cuda.synchronize()
    samples = {"production": [], "candidate": []}
    for pair in range(pairs):
        order = (
            (("production", None), ("candidate", precision_by_n))
            if pair % 2 == 0
            else (("candidate", precision_by_n), ("production", None))
        )
        for name, config in order:
            clear_l2_cache()
            begin = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            begin.record()
            output = parent_call(data, config)
            end.record()
            end.synchronize()
            samples[name].append(begin.elapsed_time(end))
            del output
    production = statistics.median(samples["production"])
    candidate = statistics.median(samples["candidate"])
    return {
        "production_median_ms": production,
        "candidate_median_ms": candidate,
        "speedup": production / candidate,
        "samples_ms": samples,
    }


@torch.no_grad()
def newton_repair(q: torch.Tensor) -> torch.Tensor:
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    try:
        gram = q.mT @ q
        return torch.baddbmm(q, q, gram, beta=1.5, alpha=-0.5)
    finally:
        torch.set_float32_matmul_precision(previous)


def replay_with_newton(
    vectors: torch.Tensor, saved: torch.Tensor
) -> torch.Tensor:
    return newton_repair(replay(vectors, saved, TF32_MODE))


@torch.no_grad()
def repair_lower_bound(
    capture: dict,
    repeats: int,
) -> dict:
    raw = capture["vectors"]
    saved = capture["saved"]
    production_output = sub._tensor_wy_backtransform_saved_(
        raw.clone(), saved
    )
    tf32_output = replay(raw, saved, TF32_MODE)
    repaired_output = replay_with_newton(raw, saved)
    torch.cuda.synchronize()

    production_timing = timed(
        lambda: sub._tensor_wy_backtransform_saved_(raw.clone(), saved),
        repeats,
    )
    tf32_timing = timed(
        lambda: replay(raw, saved, TF32_MODE), repeats
    )
    repaired_timing = timed(
        lambda: replay_with_newton(raw, saved), repeats
    )
    isolated_saving = (
        production_timing["median_ms"] - tf32_timing["median_ms"]
    )
    repair_cost = repaired_timing["median_ms"] - tf32_timing["median_ms"]
    return {
        "shape": capture["shape"],
        "production": production_timing,
        "tf32": tf32_timing,
        "tf32_plus_newton": repaired_timing,
        "isolated_tf32_saving_ms": isolated_saving,
        "newton_incremental_cost_ms": repair_cost,
        "repair_cost_exceeds_saving": repair_cost >= isolated_saving,
        "tf32_max_abs_difference": float(
            (tf32_output - production_output).abs().amax()
        ),
        "repaired_max_abs_difference": float(
            (repaired_output - production_output).abs().amax()
        ),
        "production_orthogonality": orthogonality_metrics(
            production_output
        ),
        "tf32_orthogonality": orthogonality_metrics(tf32_output),
        "repaired_orthogonality": orthogonality_metrics(repaired_output),
    }


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pairs", type=int, default=16)
    parser.add_argument("--repair-repeats", type=int, default=7)
    parser.add_argument("--json-out", type=Path)
    args = parser.parse_args()

    torch.cuda.set_device(0)
    started = time.time()
    cases = {
        "dense1024": {
            "data": generate_input(
                60,
                1024,
                2,
                benchmark_input_seed(75342),
                "dense",
            ),
            "precision_by_n": {256: TF32_MODE},
            "replay_n": 256,
        },
        "mixed512": {
            "data": generate_input(
                640,
                512,
                2,
                benchmark_input_seed(770001),
                "mixed",
            ),
            "precision_by_n": {320: TF32_MODE},
            "replay_n": 320,
        },
    }

    parents = {}
    failed_dimensions = set()
    for name, case in cases.items():
        output = parent_call(case["data"], case["precision_by_n"])
        torch.cuda.synchronize()
        good, message = check_implementation(case["data"], output)
        row = {
            "precision_by_n": {
                str(n): "tf32" for n in case["precision_by_n"]
            },
            "initial_check": bool(good),
            "initial_check_message": message,
            "timed": False,
        }
        if good:
            row["paired"] = paired_parent(
                case["data"], case["precision_by_n"], args.pairs
            )
            row["timed"] = True
        else:
            failed_dimensions.add(case["replay_n"])
        parents[name] = row

    repair_bounds = {}
    if failed_dimensions:
        _, captures = capture_replays(cases["mixed512"]["data"])
        selected = {}
        for capture in captures:
            n = int(capture["shape"][-1])
            if n in failed_dimensions and (
                n not in selected
                or capture["shape"][0] > selected[n]["shape"][0]
            ):
                selected[n] = capture
        for n in sorted(failed_dimensions):
            repair_bounds[str(n)] = repair_lower_bound(
                selected[n], args.repair_repeats
            )

    result = {
        "device": torch.cuda.get_device_name(0),
        "parents": parents,
        "failed_replay_dimensions": sorted(failed_dimensions),
        "repair_lower_bounds": repair_bounds,
        "dense512_n160_mapping": (
            "skipped: BW420 capture mapping contains only n256 and n320 "
            "compact-WY replays"
        ),
        "wall_seconds": time.time() - started,
    }
    print(json.dumps(result), flush=True)
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
