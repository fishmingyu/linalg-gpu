"""Re-evaluate cheap clustered/rowscale routes for mixed1024.

This is a research-only actual-seed experiment.  It first proves that the
statistics masks exactly match generator labels, then measures specialist and
system-exact components for exact35 -> {31,28,24}.  Full-parent paired A/B is
run only for variants whose component estimate saves at least 2 ms.
"""

from __future__ import annotations

import argparse
from collections import Counter
from contextlib import contextmanager
import json
from pathlib import Path
import statistics
import time

import torch

import reference as ref
import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.e288_clustered1024_specialist import clustered1024
from research.e291_mixed1024_rowscale_partition import rowscale1024
from research.tmp_mixed1024_owned import mixed_labels
from utils import clear_l2_cache


DECLARED_SEED = 770002
ACTUAL_SEED = benchmark_input_seed(DECLARED_SEED)
PARENT_THRESHOLD_MS = 2.0


def timed(function, repeats: int, warmup: int = 2) -> tuple[dict, object]:
    for _ in range(warmup):
        output = function()
        del output
    torch.cuda.synchronize()
    samples = []
    output = None
    for _ in range(repeats):
        clear_l2_cache()
        begin = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        begin.record()
        output = function()
        end.record()
        end.synchronize()
        samples.append(begin.elapsed_time(end))
    return {
        "median_ms": statistics.median(samples),
        "minimum_ms": min(samples),
        "mean_ms": statistics.mean(samples),
        "samples_ms": samples,
    }, output


@torch.no_grad()
def route_masks(data: torch.Tensor) -> dict[str, torch.Tensor]:
    _, repeated, _, stats = sub._e094_fused_n1024_route(data)
    trace = stats[:, 0]
    frobenius_squared = stats[:, 1].clamp_min(1.0e-30)
    dynamic = stats[:, 3] / stats[:, 2].clamp_min(1.0e-30)
    ratio = trace / frobenius_squared.sqrt()
    dense = (
        (dynamic > 1.0e3)
        & (dynamic < 1.0e6)
        & (ratio.abs() < 0.5)
    )
    rowscale = dynamic >= 1.0e6
    clustered = (
        (dynamic < 1.01)
        & (ratio > 10.0)
        & (ratio < 12.0)
        & ~dense
    )
    repeated = repeated & ~(dense | rowscale | clustered)
    production_repeated = repeated | torch.zeros_like(repeated)
    # The proposed masks are disjoint from current dense/repeated routes.
    production_exact = ~(dense | production_repeated)
    return {
        "dense": dense,
        "repeated": production_repeated,
        "clustered": clustered,
        "rowscale": rowscale,
        "production_exact": production_exact,
        "clustered_exact": production_exact & ~clustered,
        "rowscale_exact": production_exact & ~rowscale,
        "combined_exact": production_exact & ~(clustered | rowscale),
    }


def label_mask(labels: torch.Tensor, profile: str) -> torch.Tensor:
    return labels == ref._MIXED_PROFILES.index(profile)


def compare_mask(
    observed: torch.Tensor, expected: torch.Tensor
) -> dict[str, int | bool]:
    false_positive = observed & ~expected
    false_negative = expected & ~observed
    return {
        "observed_count": int(observed.sum()),
        "expected_count": int(expected.sum()),
        "false_positive": int(false_positive.sum()),
        "false_negative": int(false_negative.sum()),
        "exact_match": bool(torch.equal(observed, expected)),
    }


def system_exact(matrix: torch.Tensor):
    values, vectors = torch.linalg.eigh(matrix)
    return vectors, values


def repeated_specialist(matrix: torch.Tensor):
    vectors, values = sub.mixed_repeated_krylov_eigh(
        matrix, seed_width=112
    )
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    eye = torch.eye(1024, device=matrix.device).expand(
        matrix.shape[0], -1, -1
    )
    vectors = 0.5 * vectors @ (3.0 * eye - vectors.mT @ vectors)
    torch.set_float32_matmul_precision(previous)
    return vectors, values


@torch.no_grad()
def candidate_partition(
    data: torch.Tensor,
    repeated: torch.Tensor,
    stats: torch.Tensor,
    *,
    use_clustered: bool,
    use_rowscale: bool,
):
    trace = stats[:, 0]
    frobenius_squared = stats[:, 1].clamp_min(1.0e-30)
    dynamic = stats[:, 3] / stats[:, 2].clamp_min(1.0e-30)
    ratio = trace / frobenius_squared.sqrt()
    dense = (
        (dynamic > 1.0e3)
        & (dynamic < 1.0e6)
        & (ratio.abs() < 0.5)
    )
    clustered = (
        (dynamic < 1.01)
        & (ratio > 10.0)
        & (ratio < 12.0)
        & ~dense
    )
    rowscale = dynamic >= 1.0e6
    if not use_clustered:
        clustered = torch.zeros_like(clustered)
    if not use_rowscale:
        rowscale = torch.zeros_like(rowscale)
    repeated = repeated & ~(dense | clustered | rowscale)
    exact = ~(dense | repeated | clustered | rowscale)

    vectors = torch.empty_like(data)
    values = torch.empty(data.shape[:-1], device=data.device)
    if bool(dense.any().item()):
        q, l = sub._dense_1024_specialized(
            data[dense].contiguous(), low_precision_sign=True
        )
        vectors[dense], values[dense] = q, l
    if bool(repeated.any().item()):
        q, l = repeated_specialist(data[repeated].contiguous())
        vectors[repeated], values[repeated] = q, l
    if bool(clustered.any().item()):
        q, l = clustered1024(data[clustered].contiguous())
        vectors[clustered], values[clustered] = q, l
    if bool(rowscale.any().item()):
        q, l = rowscale1024(data[rowscale].contiguous())
        vectors[rowscale], values[rowscale] = q, l
    if bool(exact.any().item()):
        l, q = torch.linalg.eigh(data[exact].contiguous())
        vectors[exact], values[exact] = q, l
    return vectors, values


@contextmanager
def patched_parent(kind: str):
    original = sub._mixed_1024_repeated_partitioned
    if kind != "production":
        use_clustered = kind in ("clustered", "combined")
        use_rowscale = kind in ("rowscale", "combined")
        sub._mixed_1024_repeated_partitioned = (
            lambda data, repeated, stats: candidate_partition(
                data,
                repeated,
                stats,
                use_clustered=use_clustered,
                use_rowscale=use_rowscale,
            )
        )
    try:
        yield
    finally:
        sub._mixed_1024_repeated_partitioned = original


def run_parent(data: torch.Tensor, kind: str):
    with patched_parent(kind):
        return sub.custom_kernel(data)


@torch.no_grad()
def paired_parent(
    data: torch.Tensor, kind: str, repeats: int
) -> dict:
    # Warm both sides before alternating order to control clock/order drift.
    for name in ("production", kind, kind, "production"):
        output = run_parent(data, name)
        del output
    torch.cuda.synchronize()
    samples = {"production": [], kind: []}
    for repeat in range(repeats):
        order = ("production", kind) if repeat % 2 == 0 else (
            kind,
            "production",
        )
        for name in order:
            clear_l2_cache()
            begin = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            begin.record()
            output = run_parent(data, name)
            end.record()
            end.synchronize()
            samples[name].append(begin.elapsed_time(end))
            del output
    output = run_parent(data, kind)
    torch.cuda.synchronize()
    good, message = check_implementation(data, output)
    rows = {}
    for name in ("production", kind):
        rows[name] = {
            "median_ms": statistics.median(samples[name]),
            "minimum_ms": min(samples[name]),
            "mean_ms": statistics.mean(samples[name]),
            "samples_ms": samples[name],
        }
    return {
        **rows,
        "observed_saving_ms": rows["production"]["median_ms"]
        - rows[kind]["median_ms"],
        "candidate_check": bool(good),
        "candidate_check_message": message,
    }


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--parent-repeats", type=int, default=7)
    parser.add_argument("--json-out", type=Path)
    args = parser.parse_args()

    if ACTUAL_SEED != 770044:
        raise RuntimeError(f"unexpected actual seed {ACTUAL_SEED}")
    torch.cuda.set_device(0)
    started = time.time()
    data = generate_input(60, 1024, 2, ACTUAL_SEED, "mixed")
    labels = mixed_labels(60, 1024, ACTUAL_SEED)
    masks = route_masks(data)
    counts = Counter(
        ref._MIXED_PROFILES[index] for index in labels.cpu().tolist()
    )

    classification = {
        name: compare_mask(masks[name], label_mask(labels, name))
        for name in ("dense", "repeated", "clustered", "rowscale")
    }
    exact_expected = ~(label_mask(labels, "dense") | label_mask(labels, "repeated"))
    classification["production_exact"] = compare_mask(
        masks["production_exact"], exact_expected
    )
    if not all(row["exact_match"] for row in classification.values()):
        raise RuntimeError(f"classification mismatch: {classification}")

    expected_exact_counts = {
        "production": 35,
        "clustered": 31,
        "rowscale": 28,
        "combined": 24,
    }
    exact_masks = {
        "production": masks["production_exact"],
        "clustered": masks["clustered_exact"],
        "rowscale": masks["rowscale_exact"],
        "combined": masks["combined_exact"],
    }
    actual_exact_counts = {
        name: int(mask.sum()) for name, mask in exact_masks.items()
    }
    if actual_exact_counts != expected_exact_counts:
        raise RuntimeError(
            f"exact counts {actual_exact_counts} != {expected_exact_counts}"
        )

    specialist_rows = {}
    for name, function in (
        ("clustered", clustered1024),
        ("rowscale", rowscale1024),
    ):
        mask = masks[name]
        matrix = data[mask].contiguous()
        timing, output = timed(
            lambda function=function, matrix=matrix: function(matrix),
            args.repeats,
        )
        good, message = check_implementation(matrix, output)
        specialist_rows[name] = {
            "batch": int(matrix.shape[0]),
            **timing,
            "check": bool(good),
            "check_message": message,
        }

    exact_rows = {}
    for name, mask in exact_masks.items():
        matrix = data[mask].contiguous()
        timing, output = timed(
            lambda matrix=matrix: system_exact(matrix), args.repeats
        )
        good, message = check_implementation(matrix, output)
        exact_rows[name] = {
            "batch": int(matrix.shape[0]),
            **timing,
            "check": bool(good),
            "check_message": message,
        }

    base_exact_ms = exact_rows["production"]["median_ms"]
    estimates = {}
    for name in ("clustered", "rowscale", "combined"):
        specialist_ms = 0.0
        specialists_correct = True
        if name in ("clustered", "combined"):
            specialist_ms += specialist_rows["clustered"]["median_ms"]
            specialists_correct &= specialist_rows["clustered"]["check"]
        if name in ("rowscale", "combined"):
            specialist_ms += specialist_rows["rowscale"]["median_ms"]
            specialists_correct &= specialist_rows["rowscale"]["check"]
        candidate_ms = exact_rows[name]["median_ms"] + specialist_ms
        saving_ms = base_exact_ms - candidate_ms
        estimates[name] = {
            "exact_remainder_ms": exact_rows[name]["median_ms"],
            "specialist_sum_ms": specialist_ms,
            "estimated_total_ms": candidate_ms,
            "estimated_saving_ms": saving_ms,
            "specialists_correct": specialists_correct,
            "timing_eligible": saving_ms >= PARENT_THRESHOLD_MS,
            "parent_eligible": (
                specialists_correct
                and saving_ms >= PARENT_THRESHOLD_MS
            ),
        }

    parent_rows = {}
    for name, estimate in estimates.items():
        if estimate["parent_eligible"]:
            parent_rows[name] = paired_parent(
                data, name, args.parent_repeats
            )

    result = {
        "declared_seed": DECLARED_SEED,
        "actual_seed": ACTUAL_SEED,
        "profile_counts": dict(counts),
        "classification": classification,
        "exact_counts": actual_exact_counts,
        "specialists": specialist_rows,
        "system_exact_remainders": exact_rows,
        "estimates": estimates,
        "parent_threshold_ms": PARENT_THRESHOLD_MS,
        "paired_parents": parent_rows,
        "wall_seconds": time.time() - started,
    }
    print(json.dumps(result), flush=True)
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
