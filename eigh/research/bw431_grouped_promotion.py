"""32-pair and rotation gate for the BW430 one-pack grouped DAG."""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
from pathlib import Path

import torch

import submission as sub
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.bw430_mixed1024_grouped_profile import (
    DECLARED_SEED,
    grouped_candidate,
    paired_ab,
    partition_masks,
    strip_output,
)


GLOBAL_ROTATIONS = (17, 5907, 99173, 20260703)


def robust_pair_metrics(record: dict) -> dict:
    baseline = record["baseline_samples_ms"]
    candidate = record["candidate_samples_ms"]
    deltas = [a - b for a, b in zip(baseline, candidate)]
    baseline_median = statistics.median(baseline)
    candidate_median = statistics.median(candidate)
    keep = [
        index
        for index, (a, b) in enumerate(zip(baseline, candidate))
        if a <= 1.25 * baseline_median and b <= 1.25 * candidate_median
    ]
    filtered_baseline = [baseline[index] for index in keep]
    filtered_candidate = [candidate[index] for index in keep]
    filtered_a = statistics.median(filtered_baseline)
    filtered_b = statistics.median(filtered_candidate)
    return {
        "paired_delta_median_ms": statistics.median(deltas),
        "paired_delta_fraction_of_baseline": statistics.median(deltas)
        / baseline_median,
        "outlier_rule": "drop pair if either sample > 1.25x its series median",
        "kept_pairs": len(keep),
        "dropped_pair_indices": [
            index for index in range(len(deltas)) if index not in keep
        ],
        "filtered_baseline_median_ms": filtered_a,
        "filtered_candidate_median_ms": filtered_b,
        "filtered_improvement_fraction": 1.0 - filtered_b / filtered_a,
        "last16_improvement_fraction": 1.0
        - statistics.median(candidate[-16:])
        / statistics.median(baseline[-16:]),
    }


def counts_and_info(data: torch.Tensor) -> tuple[dict[str, int], list[int]]:
    _, repeated, _, stats = sub._e094_fused_n1024_route(data)
    dense, repeated, exact = partition_masks(repeated, stats)
    counts = {
        "dense": int(dense.sum().item()),
        "repeated": int(repeated.sum().item()),
        "exact": int(exact.sum().item()),
    }
    solver = sub._XSYEV_CACHE[(data.device.index, data.shape[-1])]
    torch.cuda.synchronize()
    info = solver.info[: counts["exact"]].cpu().tolist()
    return counts, info


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pairs", type=int, default=32)
    parser.add_argument(
        "--json-out",
        type=Path,
        default=Path("results/bw431_grouped_promotion.json"),
    )
    args = parser.parse_args()

    submission_path = Path(sub.__file__)
    snippet_path = Path(__file__).with_name("bw431_grouped_production_snippet.py")
    data = generate_input(
        60, 1024, 2, benchmark_input_seed(DECLARED_SEED), "mixed"
    )
    actual = paired_ab(data, grouped_candidate, pairs=args.pairs)
    actual_output = actual["output"]
    actual_checker = check_implementation(data, actual_output)
    actual_counts, actual_info = counts_and_info(data)
    robust = robust_pair_metrics(actual)

    rotations = []
    all_correct = bool(actual_checker[0])
    all_info_zero = all(value == 0 for value in actual_info)
    for global_seed in GLOBAL_ROTATIONS:
        combined_seed = _combine(DECLARED_SEED, global_seed)
        rotation_data = generate_input(
            60, 1024, 2, combined_seed, "mixed"
        )
        output = grouped_candidate(rotation_data)
        torch.cuda.synchronize()
        checker = check_implementation(rotation_data, output)
        counts, info = counts_and_info(rotation_data)
        row = {
            "global_seed": global_seed,
            "combined_seed": combined_seed,
            "counts": counts,
            "info": info,
            "info_all_zero": all(value == 0 for value in info),
            "checker": checker,
        }
        rotations.append(row)
        all_correct &= bool(checker[0])
        all_info_zero &= bool(row["info_all_zero"])

    minimum = 0.005
    promote = (
        actual["improvement_fraction"] >= minimum
        and robust["filtered_improvement_fraction"] >= minimum
        and all_correct
        and all_info_zero
    )
    result = {
        "submission_sha256": hashlib.sha256(
            submission_path.read_bytes()
        ).hexdigest(),
        "snippet_sha256": hashlib.sha256(snippet_path.read_bytes()).hexdigest(),
        "device": torch.cuda.get_device_name(),
        "queue_model": "single default CUDA queue; no stream API",
        "actual": {
            **strip_output(actual),
            "counts": actual_counts,
            "robustness": robust,
            "info": actual_info,
            "info_all_zero": all(value == 0 for value in actual_info),
            "checker": actual_checker,
        },
        "rotations": rotations,
        "decision": {
            "minimum_improvement_fraction": minimum,
            "all_correct": all_correct,
            "all_info_zero": all_info_zero,
            "promote": promote,
        },
        "production_patch": {
            "replace_function": "_mixed_1024_repeated_partitioned",
            "add_kernels": [
                "_bw431_scatter_ordinary",
                "_bw431_scatter_exact_transpose",
            ],
            "source": str(snippet_path),
            "submission_modified": False,
        },
    }
    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
