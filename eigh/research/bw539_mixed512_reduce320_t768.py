"""Gate a fixed 768-thread n320 blocked reduction on mixed512.

The larger band32 reduction was audited first and found exhausted by existing
negative cluster/DSM/barrier results.  This research-only candidate makes the
single allowed pivot to the next >=3 ms subgraph: the owned n320 EVD leaf in
the mixed dense group.  No submission source is modified.
"""

from __future__ import annotations

from contextlib import contextmanager
import argparse
import hashlib
import json
from pathlib import Path
import statistics

import torch

import submission as sub
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.bw458_n320_parallel_mgs import capture_leaf
from research.e404_n320_reduce768 import leaf as candidate_leaf
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
FROZEN_HASH = "55c90e01631c9d5ddc9fc08efe2d3986c323768b36d1131fd12e9d5207c58c1d"
DECLARED_SEED = 770001
ROTATIONS = (17, 5907, 99173, 20260703)
ORIGINAL_LEAF = sub.owned_eigh_n320


def submission_hash() -> str:
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def matrix_for(declared_seed: int) -> torch.Tensor:
    return generate_input(
        640,
        512,
        2,
        benchmark_input_seed(declared_seed),
        "mixed",
    )


@contextmanager
def patched():
    sub.owned_eigh_n320 = candidate_leaf
    try:
        yield
    finally:
        sub.owned_eigh_n320 = ORIGINAL_LEAF


def parent(data: torch.Tensor, candidate: bool):
    if not candidate:
        return sub.custom_kernel(data)
    with patched():
        return sub.custom_kernel(data)


def elapsed(function):
    clear_l2_cache()
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    begin.record()
    output = function()
    end.record()
    end.synchronize()
    value = begin.elapsed_time(end)
    del output
    return value


def strict_pairs(production, candidate, pairs: int):
    for function in (production, candidate, candidate, production):
        output = function()
        del output
    torch.cuda.synchronize()
    samples = {"production": [], "candidate": []}
    savings = []
    for pair in range(pairs):
        order = (
            (("production", production), ("candidate", candidate))
            if pair % 2 == 0
            else (("candidate", candidate), ("production", production))
        )
        local = {}
        for name, function in order:
            local[name] = elapsed(function)
            samples[name].append(local[name])
        savings.append(local["production"] - local["candidate"])
    production_median = statistics.median(samples["production"])
    candidate_median = statistics.median(samples["candidate"])
    paired_saving = statistics.median(savings)
    return {
        "pairs": pairs,
        "production_median_ms": production_median,
        "candidate_median_ms": candidate_median,
        "median_paired_saving_ms": paired_saving,
        "paired_improvement_fraction": paired_saving / production_median,
        "independent_improvement_fraction": (
            1.0 - candidate_median / production_median
        ),
        "candidate_faster_pairs": sum(value > 0.0 for value in savings),
        "paired_savings_ms": savings,
        "samples_ms": samples,
    }


@torch.no_grad()
def leaf_equivalence(leaves):
    production = ORIGINAL_LEAF(leaves)
    candidate = candidate_leaf(leaves)
    torch.cuda.synchronize()
    result = {
        "shape": list(leaves.shape),
        "value_max_abs_difference": float(
            (candidate[1] - production[1]).abs().amax().item()
        ),
        "vector_abs_max_difference": float(
            (candidate[0].abs() - production[0].abs()).abs().amax().item()
        ),
    }
    del production, candidate
    return result


@torch.no_grad()
def parent_checks(data):
    production = parent(data, False)
    candidate = parent(data, True)
    torch.cuda.synchronize()
    result = {
        "production": check_implementation(data, production),
        "candidate": check_implementation(data, candidate),
        "value_max_abs_difference": float(
            (candidate[1] - production[1]).abs().amax().item()
        ),
        "vector_abs_max_difference": float(
            (candidate[0].abs() - production[0].abs()).abs().amax().item()
        ),
    }
    del production, candidate
    return result


@torch.no_grad()
def route_counts(data):
    masks = sub.mixed_profile_masks(data)
    return {
        name: int(mask.sum().item()) for name, mask in masks.items()
    }


@torch.no_grad()
def evaluate(actual_pairs: int, rotation_pairs: int, leaf_pairs: int):
    observed_hash = submission_hash()
    if observed_hash != FROZEN_HASH:
        raise RuntimeError(
            f"submission hash changed: expected {FROZEN_HASH}, got {observed_hash}"
        )
    current = int(torch.cuda.current_stream().cuda_stream)
    default = int(torch.cuda.default_stream().cuda_stream)
    if current != default:
        raise RuntimeError("BW539 requires the default CUDA stream")

    actual = matrix_for(DECLARED_SEED)
    leaves = capture_leaf(actual)
    leaf_timing = strict_pairs(
        lambda: ORIGINAL_LEAF(leaves),
        lambda: candidate_leaf(leaves),
        leaf_pairs,
    )
    actual_checks = parent_checks(actual)
    actual_parent = strict_pairs(
        lambda: parent(actual, False),
        lambda: parent(actual, True),
        actual_pairs,
    )
    stage_fraction = (
        leaf_timing["production_median_ms"]
        / actual_parent["production_median_ms"]
    )
    cases = {
        "actual": {
            "declared_seed": DECLARED_SEED,
            "evaluator_seed": benchmark_input_seed(DECLARED_SEED),
            "route_counts": route_counts(actual),
            "checks": actual_checks,
            "parent_timing": actual_parent,
        }
    }
    del actual

    for global_seed in ROTATIONS:
        declared = _combine(DECLARED_SEED, global_seed)
        data = matrix_for(declared)
        checks = parent_checks(data)
        timing = strict_pairs(
            lambda data=data: parent(data, False),
            lambda data=data: parent(data, True),
            rotation_pairs,
        )
        cases[f"rotation_{global_seed}"] = {
            "global_seed": global_seed,
            "declared_seed": declared,
            "evaluator_seed": benchmark_input_seed(declared),
            "route_counts": route_counts(data),
            "checks": checks,
            "parent_timing": timing,
        }
        print(
            "rotation",
            global_seed,
            {
                "checks": checks["production"][0]
                and checks["candidate"][0],
                "paired_improvement": timing[
                    "paired_improvement_fraction"
                ],
                "wins": timing["candidate_faster_pairs"],
            },
            flush=True,
        )
        del data

    all_checks = all(
        row["checks"]["production"][0]
        and row["checks"]["candidate"][0]
        for row in cases.values()
    )
    all_parent_half_percent = all(
        row["parent_timing"]["paired_improvement_fraction"] >= 0.005
        for row in cases.values()
    )
    all_consistent = all(
        row["parent_timing"]["median_paired_saving_ms"] > 0.0
        and row["parent_timing"]["candidate_faster_pairs"]
        >= 0.75 * row["parent_timing"]["pairs"]
        for row in cases.values()
    )
    promote = (
        stage_fraction >= 0.10
        and all_checks
        and all_parent_half_percent
        and all_consistent
    )
    return {
        "submission_sha256": observed_hash,
        "device": torch.cuda.get_device_name(),
        "stream": {"current": current, "default": default},
        "submission_modified": False,
        "profile_ledger_ms": {
            "mixed512_parent_profile": 59.5144,
            "owned_exact_band_inclusive": 11.8940,
            "band32_to_tridiagonal": 8.6678,
            "band_sparse_wy_replay": 1.7490,
            "lowrank_inclusive": 10.0756,
            "dense_inclusive": 10.1102,
            "owned_n320_leaf": 5.4285,
            "owned_n320_reduction": 3.1602,
            "owned_n320_solve": 1.7434,
            "owned_n320_replay": 0.6721,
        },
        "prior_art_pivot": {
            "first_stage": "band32_to_tridiagonal_n512",
            "reason_closed": [
                "BW439 cluster/DSM exceeded 30 seconds at 100% GPU",
                "BW411 cluster16 regressed 8.54 to 21.74 ms",
                "E404 named barriers saved only 0.020 ms",
                "BW438 fused replay regressed the mixed parent by 4.9%",
                "E400 CUDA replay variants regressed the mixed parent",
            ],
            "single_pivot": "owned n320 fixed blocked reduction",
        },
        "candidate": "n320 block4 reduction, 768 threads, G2, 48 rows/tile",
        "first_cqr_pooling_touched": False,
        "half_projectors_touched": False,
        "mechanical_tma_or_tldot_translation": False,
        "leaf_equivalence": leaf_equivalence(leaves),
        "leaf_timing": leaf_timing,
        "measured_stage_fraction": stage_fraction,
        "cases": cases,
        "gate": {
            "stage_ge_10_percent": stage_fraction >= 0.10,
            "all_official_checks_passed": all_checks,
            "all_parent_paired_ge_half_percent": all_parent_half_percent,
            "all_cases_positive_and_ge_75pct_wins": all_consistent,
            "passed": promote,
        },
        "decision": (
            "promote route-local owned320 reduction"
            if promote
            else "close candidate; no second pivot permitted in this round"
        ),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--actual-pairs", type=int, default=40)
    parser.add_argument("--rotation-pairs", type=int, default=12)
    parser.add_argument("--leaf-pairs", type=int, default=24)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "results" / "bw539_mixed512_reduce320_t768.json",
    )
    args = parser.parse_args()
    result = evaluate(
        args.actual_pairs, args.rotation_pairs, args.leaf_pairs
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(
        json.dumps(
            {
                "leaf_timing": result["leaf_timing"],
                "stage_fraction": result["measured_stage_fraction"],
                "actual_parent": result["cases"]["actual"]["parent_timing"],
                "gate": result["gate"],
                "decision": result["decision"],
            },
            indent=2,
        ),
        flush=True,
    )
    print(f"wrote {args.output}", flush=True)


if __name__ == "__main__":
    main()
