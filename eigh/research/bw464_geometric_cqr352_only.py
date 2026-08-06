"""Independent timing and robustness check for the E466 CQR-only salvage."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
from pathlib import Path
import statistics

import torch

import submission as sub
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.e466_cqr352_factor_solve_attribution import make_cqr
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
DECLARED_SEED = 780007
ROTATIONS = (17, 5907, 99173, 20260703)
ORIGINAL_CQR = sub.cholesky_orthonormalize
CANDIDATE_CQR = make_cqr("block_owned", "torch")


@contextmanager
def candidate_patch():
    sub.cholesky_orthonormalize = CANDIDATE_CQR
    try:
        yield
    finally:
        sub.cholesky_orthonormalize = ORIGINAL_CQR


def data_for(seed: int):
    return generate_input(60, 1024, 0, seed, "lapack_dense_geometric_spectrum")


@torch.no_grad()
def parent(data, candidate: bool):
    if not candidate:
        return sub.custom_kernel(data)
    with candidate_patch():
        return sub.custom_kernel(data)


def elapsed(function):
    clear_l2_cache()
    begin = torch.cuda.Event(True)
    end = torch.cuda.Event(True)
    begin.record()
    output = function()
    end.record()
    end.synchronize()
    value = begin.elapsed_time(end)
    del output
    return value


@torch.no_grad()
def paired(data, pairs: int):
    for _ in range(4):
        parent(data, False)
        parent(data, True)
    torch.cuda.synchronize()
    samples = {"production": [], "candidate": []}
    deltas = []
    for pair_index in range(pairs):
        order = (("production", False), ("candidate", True))
        if pair_index & 1:
            order = tuple(reversed(order))
        local = {}
        for name, candidate in order:
            local[name] = elapsed(lambda c=candidate: parent(data, c))
            samples[name].append(local[name])
        deltas.append(local["candidate"] - local["production"])
        print(pair_index, local, flush=True)
    production = statistics.median(samples["production"])
    candidate = statistics.median(samples["candidate"])
    return {
        "pairs": pairs,
        "production_median_ms": production,
        "candidate_median_ms": candidate,
        "speedup": production / candidate,
        "improvement_fraction": 1.0 - candidate / production,
        "paired_delta_median_ms": statistics.median(deltas),
        "faster_pairs": sum(delta < 0 for delta in deltas),
        "samples_ms": samples,
    }


@torch.no_grad()
def checks(data):
    with candidate_patch():
        output = sub.custom_kernel(data)
        direct = sub._lowrank_geometric352_eigh(data)
    return {
        "parent": check_implementation(data, output),
        "direct_before_certificate": check_implementation(data, direct),
    }


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pairs", type=int, default=32)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "results" / "bw464_geometric_cqr352_only.json",
    )
    args = parser.parse_args()
    current = int(torch.cuda.current_stream().cuda_stream)
    default = int(torch.cuda.default_stream().cuda_stream)
    if current != default:
        raise RuntimeError("requires the default CUDA queue")
    actual = data_for(benchmark_input_seed(DECLARED_SEED))
    result = {
        "device": torch.cuda.get_device_name(),
        "stream": {"current": current, "default": default},
        "candidate": "outer n352 pass-1 CQR only: block-owned 176+176 factor, torch tall solve",
        "actual_checker": checks(actual),
        "parent_timing": paired(actual, args.pairs),
        "rotations": [],
        "known_fuzz": None,
        "submission_modified": False,
    }
    for global_seed in ROTATIONS:
        seed = _combine(DECLARED_SEED, global_seed)
        row = {"global_seed": global_seed, "combined_seed": seed, **checks(data_for(seed))}
        result["rotations"].append(row)
        print("rotation", global_seed, row, flush=True)
    result["known_fuzz"] = {"raw_seed": 99173, **checks(data_for(99173))}
    result["all_checks_pass"] = (
        result["actual_checker"]["parent"][0]
        and result["actual_checker"]["direct_before_certificate"][0]
        and all(
            row["parent"][0] and row["direct_before_certificate"][0]
            for row in result["rotations"]
        )
        and result["known_fuzz"]["parent"][0]
        and result["known_fuzz"]["direct_before_certificate"][0]
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
