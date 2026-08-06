"""Parent/rotation gate for the n512 sparse-WY 16-column replay."""

from __future__ import annotations

from contextlib import contextmanager
import argparse
import json
from pathlib import Path
import statistics

import torch

from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
import submission as sub
from utils import clear_l2_cache


@torch.no_grad()
def replay16(vectors: torch.Tensor, reflectors: torch.Tensor) -> torch.Tensor:
    batch = vectors.shape[0]
    factors = torch.empty(
        (batch, 16, 16, 32, 32),
        device=vectors.device,
        dtype=torch.float32,
    )
    sub._e243_build_band32_sparse_wy_kernel[(batch, 16, 16)](
        reflectors, factors, num_warps=2, num_stages=1
    )
    output = vectors.clone()
    sub._e243_band32_sparse_wy_replay_kernel[(batch, 32)](
        output,
        reflectors,
        factors,
        block_cols=16,
        num_warps=2,
        num_stages=1,
    )
    return output


@contextmanager
def candidate_scope():
    original = sub._e243_band32_sparse_wy_replay
    sub._e243_band32_sparse_wy_replay = replay16
    try:
        yield
    finally:
        sub._e243_band32_sparse_wy_replay = original


def call(data: torch.Tensor, candidate: bool):
    if candidate:
        with candidate_scope():
            return sub.custom_kernel(data)
    return sub.custom_kernel(data)


def paired(data: torch.Tensor, pairs: int) -> dict:
    for flag in (False, True, True, False):
        output = call(data, flag)
        del output
    torch.cuda.synchronize()
    samples = {"production": [], "candidate": []}
    output = None
    deltas = []
    for pair in range(pairs):
        local = {}
        for flag in ((False, True) if pair % 2 == 0 else (True, False)):
            clear_l2_cache()
            begin = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            begin.record()
            current = call(data, flag)
            end.record()
            end.synchronize()
            name = "candidate" if flag else "production"
            value = begin.elapsed_time(end)
            samples[name].append(value)
            local[name] = value
            if flag:
                output = current
            else:
                del current
        deltas.append(local["candidate"] - local["production"])
    production = statistics.median(samples["production"])
    candidate = statistics.median(samples["candidate"])
    return {
        "pairs": pairs,
        "production_median_ms": production,
        "candidate_median_ms": candidate,
        "speedup": production / candidate,
        "improvement_fraction": 1.0 - candidate / production,
        "paired_delta_median_ms": statistics.median(deltas),
        "candidate_faster_pairs": sum(value < 0 for value in deltas),
        "samples_ms": samples,
        "checker": check_implementation(data, output),
    }


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pairs", type=int, default=32)
    parser.add_argument(
        "--json-out",
        type=Path,
        default=Path("results/bw431_sparse_wy512_tiling_parent.json"),
    )
    args = parser.parse_args()
    cases = {
        "mixed512": (640, 512, 2, 770001, "mixed"),
        "dense2048": (8, 2048, 1, 224466, "dense"),
    }
    result = {
        "device": torch.cuda.get_device_name(),
        "configuration": {
            "factor_warps": 2,
            "replay_block_cols": 16,
            "replay_warps": 2,
            "single_default_queue": True,
        },
        "actual": {},
        "rotations": [],
    }
    for name, (batch, n, cond, seed, profile) in cases.items():
        data = generate_input(
            batch, n, cond, benchmark_input_seed(seed), profile
        )
        result["actual"][name] = paired(data, args.pairs)
        print(name, result["actual"][name], flush=True)

    for global_seed in (17, 5907, 99173, 20260703):
        for name, (batch, n, cond, seed, profile) in cases.items():
            data = generate_input(
                batch, n, cond, _combine(seed, global_seed), profile
            )
            output = call(data, True)
            torch.cuda.synchronize()
            check = check_implementation(data, output)
            row = {
                "global_seed": global_seed,
                "case": name,
                "check": check,
            }
            result["rotations"].append(row)
            print(row, flush=True)

    result["decision"] = {
        "all_checks": all(
            row["checker"][0] for row in result["actual"].values()
        )
        and all(row["check"][0] for row in result["rotations"]),
        "both_actual_positive": all(
            row["improvement_fraction"] > 0.0
            for row in result["actual"].values()
        ),
    }
    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result["decision"]), flush=True)


if __name__ == "__main__":
    main()
