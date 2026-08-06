"""Cross-seed and 32-pair gate for the stackable BW421 TF32 routes."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import statistics
import time

import torch

from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.bw421_compact_wy_tf32_parent import parent_call
from utils import clear_l2_cache


GLOBAL_ROTATIONS = (17, 5907, 99173, 20260703)
ROUTES = {
    "dense1024": {
        "batch": 60,
        "n": 1024,
        "cond": 2,
        "base_seed": 75342,
        "case": "dense",
        "precision_by_n": {256: 2},
    },
    "mixed512": {
        "batch": 640,
        "n": 512,
        "cond": 2,
        "base_seed": 770001,
        "case": "mixed",
        "precision_by_n": {320: 2},
    },
}


def paired_32(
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
    paired_deltas = [
        candidate_ms - production_ms
        for production_ms, candidate_ms in zip(
            samples["production"], samples["candidate"]
        )
    ]

    # Distribution-free 95% confidence interval for the population median.
    # Choose the tightest symmetric order-statistic interval whose omitted
    # binomial tail probability is at most 2.5% on each side.
    ordered_deltas = sorted(paired_deltas)
    lower_rank = 1
    for rank in range(1, len(ordered_deltas) // 2 + 1):
        tail = sum(
            math.comb(len(ordered_deltas), index)
            for index in range(rank)
        ) / (2 ** len(ordered_deltas))
        if tail <= 0.025:
            lower_rank = rank
        else:
            break
    paired_delta_ci95 = [
        ordered_deltas[lower_rank - 1],
        ordered_deltas[len(ordered_deltas) - lower_rank],
    ]
    rounds = []
    for start in range(0, pairs, 8):
        stop = min(start + 8, pairs)
        p = statistics.median(samples["production"][start:stop])
        c = statistics.median(samples["candidate"][start:stop])
        round_deltas = paired_deltas[start:stop]
        paired_delta = statistics.median(round_deltas)
        rounds.append(
            {
                "pair_start": start,
                "pair_stop": stop,
                "production_median_ms": p,
                "candidate_median_ms": c,
                "delta_ms": c - p,
                "paired_delta_median_ms": paired_delta,
                "paired_candidate_faster_count": sum(
                    delta < 0 for delta in round_deltas
                ),
                "speedup": p / c,
                "candidate_faster": paired_delta < 0,
            }
        )
    return {
        "pairs": pairs,
        "production_median_ms": production,
        "candidate_median_ms": candidate,
        "delta_ms": candidate - production,
        "speedup": production / candidate,
        "samples_ms": samples,
        "paired_delta_ms": paired_deltas,
        "paired_delta_median_ms": statistics.median(paired_deltas),
        "paired_delta_median_ci95_ms": paired_delta_ci95,
        "paired_candidate_faster_count": sum(
            delta < 0 for delta in paired_deltas
        ),
        "rounds_8pair": rounds,
        "all_rounds_candidate_faster": all(
            row["candidate_faster"] for row in rounds
        ),
    }


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pairs", type=int, default=32)
    parser.add_argument("--json-out", type=Path)
    args = parser.parse_args()
    if args.pairs < 32 or args.pairs % 8:
        raise ValueError("pairs must be a multiple of 8 and at least 32")

    torch.cuda.set_device(0)
    started = time.time()
    rotations = []
    for global_seed in GLOBAL_ROTATIONS:
        for route_name, route in ROUTES.items():
            combined_seed = _combine(route["base_seed"], global_seed)
            data = generate_input(
                route["batch"],
                route["n"],
                route["cond"],
                combined_seed,
                route["case"],
            )
            try:
                output = parent_call(data, route["precision_by_n"])
                torch.cuda.synchronize()
                good, message = check_implementation(data, output)
            except Exception as error:
                good = False
                message = f"{type(error).__name__}: {error}"
            rotations.append(
                {
                    "global_seed": global_seed,
                    "route": route_name,
                    "base_seed": route["base_seed"],
                    "combined_seed": combined_seed,
                    "check": bool(good),
                    "check_message": message,
                }
            )
            del data

    timings = {}
    for route_name, route in ROUTES.items():
        data = generate_input(
            route["batch"],
            route["n"],
            route["cond"],
            benchmark_input_seed(route["base_seed"]),
            route["case"],
        )
        output = parent_call(data, route["precision_by_n"])
        torch.cuda.synchronize()
        good, message = check_implementation(data, output)
        timing = paired_32(data, route["precision_by_n"], args.pairs)
        timings[route_name] = {
            "actual_seed": benchmark_input_seed(route["base_seed"]),
            "check": bool(good),
            "check_message": message,
            **timing,
        }
        del data

    rotation_pass_count = sum(row["check"] for row in rotations)
    rotation_gate = rotation_pass_count == len(rotations)
    speed_gate = all(
        row["speedup"] >= 1.002 for row in timings.values()
    )
    direction_gate = all(
        row["all_rounds_candidate_faster"] for row in timings.values()
    )
    actual_check_gate = all(row["check"] for row in timings.values())
    recommend = (
        rotation_gate
        and actual_check_gate
        and speed_gate
        and direction_gate
    )

    result = {
        "device": torch.cuda.get_device_name(0),
        "global_rotations": list(GLOBAL_ROTATIONS),
        "rotations": rotations,
        "rotation_pass_count": rotation_pass_count,
        "rotation_total": len(rotations),
        "actual_seed_timings": timings,
        "gates": {
            "rotations_8_of_8": rotation_gate,
            "actual_checks": actual_check_gate,
            "both_speedup_at_least_1_002": speed_gate,
            "all_8pair_rounds_direction_consistent": direction_gate,
        },
        "integration_recommendation": (
            "integrate" if recommend else "close"
        ),
        "wall_seconds": time.time() - started,
    }
    print(json.dumps(result), flush=True)
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
