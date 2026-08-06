"""Parent accumulation test for BW416's n256 maxnreg=168 replay."""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import statistics
from pathlib import Path
from typing import Iterator

import torch

import submission as sub
from reference import check_implementation, generate_input
from research import bw416_triton_sm100_resource_sweep as bw416
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
N256_CONFIG = bw416.Config(
    num_warps=4,
    num_stages=1,
    maxnreg=168,
    num_ctas=1,
    block_rows=32,
    block_cols=64,
)
CASES = (
    ("dense1024", 60, 1024, 2, 75342, "dense"),
    ("nearrank1024", 60, 1024, 0, 770005, "nearrank"),
    ("rankdef512", 640, 512, 0, 770003, "rankdef"),
    (
        "lapack512",
        640,
        512,
        0,
        780001,
        "lapack_dense_even_spectrum",
    ),
)


@contextlib.contextmanager
def replay_adapter(coverage: dict[int, int] | None = None) -> Iterator[None]:
    original = sub._tensor_wy_backtransform_saved_

    def replacement(vectors: torch.Tensor, saved: torch.Tensor):
        n = vectors.shape[-1]
        if coverage is not None:
            coverage[n] = coverage.get(n, 0) + 1
        if n == 256:
            return bw416.replay_config(vectors, saved, N256_CONFIG)
        return original(vectors, saved)

    sub._tensor_wy_backtransform_saved_ = replacement
    try:
        yield
    finally:
        sub._tensor_wy_backtransform_saved_ = original


@torch.no_grad()
def candidate_call(matrix: torch.Tensor, coverage: dict[int, int] | None = None):
    with replay_adapter(coverage):
        return sub.custom_kernel(matrix)


def elapsed(call):
    clear_l2_cache()
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    begin.record()
    output = call()
    end.record()
    end.synchronize()
    return begin.elapsed_time(end), output


def paired_parent(matrix: torch.Tensor, pairs: int) -> dict[str, object]:
    baseline = lambda: sub.custom_kernel(matrix)
    candidate = lambda: candidate_call(matrix)
    baseline()
    candidate()
    baseline()
    candidate()
    torch.cuda.synchronize()
    samples = {"production": [], "candidate": []}
    paired_deltas = []
    for pair in range(pairs):
        order = ("production", "candidate") if pair % 2 == 0 else (
            "candidate",
            "production",
        )
        pair_samples = {}
        for name in order:
            duration, _ = elapsed(baseline if name == "production" else candidate)
            samples[name].append(duration)
            pair_samples[name] = duration
        paired_deltas.append(pair_samples["candidate"] - pair_samples["production"])
    production = statistics.median(samples["production"])
    candidate_time = statistics.median(samples["candidate"])
    return {
        "samples_ms": samples,
        "production_median_ms": production,
        "candidate_median_ms": candidate_time,
        "median_delta_ms": candidate_time - production,
        "median_paired_delta_ms": statistics.median(paired_deltas),
        "speedup": production / candidate_time,
        "relative_change_percent": 100.0 * (candidate_time / production - 1.0),
    }


def evaluate(pairs: int) -> dict[str, object]:
    result: dict[str, object] = {
        "device": torch.cuda.get_device_name(),
        "config": {
            **N256_CONFIG.__dict__,
            "dimension_dispatch": 256,
            "n320_unchanged": True,
        },
        "pairs": pairs,
        "cases": {},
    }
    measured_speedups = []
    for label, batch, n, cond, declared_seed, case in CASES:
        matrix = generate_input(
            batch, n, cond, benchmark_input_seed(declared_seed), case
        )
        coverage: dict[int, int] = {}
        candidate_output = candidate_call(matrix, coverage)
        good, message = check_implementation(matrix, candidate_output)
        row: dict[str, object] = {
            "declared_seed": declared_seed,
            "actual_seed": benchmark_input_seed(declared_seed),
            "replay_coverage": {str(key): value for key, value in coverage.items()},
            "candidate_correct": good,
            "checker": message,
        }
        mandatory_timing = label in ("dense1024", "nearrank1024")
        if (coverage.get(256, 0) > 0 or mandatory_timing) and good:
            timing = paired_parent(matrix, pairs)
            row["timing"] = timing
            if coverage.get(256, 0) > 0:
                measured_speedups.append(float(timing["speedup"]))
        elif coverage.get(256, 0) == 0:
            row["timing"] = "skipped: parent does not call n256 packed replay"
        else:
            row["timing"] = "skipped: candidate checker failed"
        result["cases"][label] = row
        print(label, row, flush=True)

    # Only affected leaderboard rows contribute.  The other rows have ratio 1.
    log_gain = sum(math.log(speedup) for speedup in measured_speedups)
    geomean_speedup = math.exp(log_gain / 13.0)
    result["summary"] = {
        "measured_rows": len(measured_speedups),
        "all_measured_positive": all(speedup > 1.0 for speedup in measured_speedups),
        "any_significant_regression": any(speedup < 0.99 for speedup in measured_speedups),
        "full13_projected_speedup": geomean_speedup,
        "full13_projected_reduction_percent": 100.0 * (1.0 - 1.0 / geomean_speedup),
    }
    if result["summary"]["any_significant_regression"]:
        result["decision"] = "close: at least one covered parent regressed over 1%"
    elif (
        result["summary"]["measured_rows"] < 2
        and result["summary"]["full13_projected_reduction_percent"] < 0.05
    ):
        result["decision"] = "close: only one covered row and full13 impact below 0.05%"
    elif result["summary"]["all_measured_positive"]:
        result["decision"] = "consistent positive parent accumulation"
    else:
        result["decision"] = "close: parent gains were not directionally consistent"
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pairs", type=int, default=8)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "results" / "bw418_n256_maxnreg_parent.json",
    )
    args = parser.parse_args()
    if args.pairs < 7:
        raise ValueError("BW418 requires at least seven AB/BA pairs")
    result = evaluate(args.pairs)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {args.output}", flush=True)


if __name__ == "__main__":
    main()
