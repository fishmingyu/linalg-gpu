"""E205 mixed1024 complete-parent and batch-economics profiler.

Uses the evaluator's first actual benchmark input (declared seed + 42), the
default CUDA queue, and cold-L2 event timing.  It never patches submission.py.
"""

from __future__ import annotations

import argparse
import json
import statistics
from collections import Counter
from pathlib import Path

import torch

import reference as ref
import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.tmp_mixed1024_owned import mixed_labels
from utils import clear_l2_cache


DECLARED_SEED = 770002
ACTUAL_SEED = benchmark_input_seed(DECLARED_SEED)


def timed(function, *, repeats: int, warmup: int = 2) -> tuple[float, list[float]]:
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
    return statistics.median(samples), samples


@torch.no_grad()
def profile_current_phases(data: torch.Tensor):
    """Replay the current repeated/exact route with event boundaries."""

    events = [torch.cuda.Event(enable_timing=True) for _ in range(9)]
    labels = (
        "route_stats_and_host_flag",
        "form_masks_and_pack",
        "dense_specialist",
        "repeated_krylov",
        "repeated_newton",
        "system_exact",
        "scatter",
        "total_tail",
    )
    events[0].record()
    flags, repeated, fast_geometric, stats = sub._e094_fused_n1024_route(data)
    events[1].record()
    trace = stats[:, 0]
    frobenius_squared = stats[:, 1].clamp_min(1.0e-30)
    dynamic = stats[:, 3] / stats[:, 2].clamp_min(1.0e-30)
    ratio = trace / frobenius_squared.sqrt()
    dense = (
        (dynamic > 1.0e3)
        & (dynamic < 1.0e6)
        & (ratio.abs() < 0.5)
    )
    repeated = repeated & ~dense
    exact = ~(dense | repeated)
    dense_data = data[dense].contiguous()
    exact_data = data[exact].contiguous()
    repeated_data = data[repeated].contiguous()
    events[2].record()
    dense_vectors, dense_values = sub._dense_1024_specialized(
        dense_data, low_precision_sign=True
    )
    events[3].record()
    repeated_vectors, repeated_values = sub.mixed_repeated_krylov_eigh(
        repeated_data, seed_width=112
    )
    events[4].record()
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    eye = torch.eye(1024, device=data.device).expand(
        repeated_data.shape[0], -1, -1
    )
    repeated_vectors = 0.5 * repeated_vectors @ (
        3.0 * eye - repeated_vectors.mT @ repeated_vectors
    )
    torch.set_float32_matmul_precision(previous)
    events[5].record()
    exact_values, exact_vectors = torch.linalg.eigh(exact_data)
    events[6].record()
    vectors = torch.empty_like(data)
    values = torch.empty(data.shape[:-1], device=data.device)
    vectors[dense], values[dense] = dense_vectors, dense_values
    vectors[exact], values[exact] = exact_vectors, exact_values
    vectors[repeated], values[repeated] = repeated_vectors, repeated_values
    events[7].record()
    # Keep one final event so every event pair is materialized before reading.
    values.add_(0.0)
    events[8].record()
    events[-1].synchronize()
    phases = {
        name: events[index].elapsed_time(events[index + 1])
        for index, name in enumerate(labels)
    }
    return (vectors, values), int(flags), dense, repeated, exact, phases


def system_output(matrix: torch.Tensor):
    values, vectors = torch.linalg.eigh(matrix)
    return vectors, values


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--json-out", type=Path)
    args = parser.parse_args()

    batch, n, cond = 60, 1024, 2
    data = generate_input(batch, n, cond, ACTUAL_SEED, "mixed")
    labels = mixed_labels(batch, n, ACTUAL_SEED)
    label_list = labels.cpu().tolist()
    counts = Counter(ref._MIXED_PROFILES[index] for index in label_list)
    print(
        f"declared_seed={DECLARED_SEED} evaluator_seed={ACTUAL_SEED} "
        f"profile_counts={dict(counts)}",
        flush=True,
    )

    current = sub.custom_kernel(data.clone())
    good, message = check_implementation(data, current)
    print(f"current_check={good} {message}", flush=True)
    if not good:
        raise RuntimeError(message)

    current_ms, current_samples = timed(
        lambda: sub.custom_kernel(data), repeats=args.repeats
    )
    system_ms, system_samples = timed(
        lambda: system_output(data), repeats=args.repeats
    )
    phase_output, flags, dense, repeated, exact, phases = profile_current_phases(data)
    phase_good, phase_message = check_implementation(data, phase_output)
    if not phase_good:
        raise RuntimeError(phase_message)
    repeated_count = int(repeated.sum())
    dense_count = int(dense.sum())
    exact_data = data[exact].contiguous()
    print(
        f"route_flags={flags} dense={dense_count} repeated={repeated_count} "
        f"exact={exact_data.shape[0]} "
        f"current_ms={current_ms:.6f} system_ms={system_ms:.6f}",
        flush=True,
    )
    print(f"phase_ms={phases}", flush=True)

    curve = []
    sizes = (1, 2, 4, 8, 12, 16, 20, 24, 32, 40, 48, exact_data.shape[0], 60)
    for size in dict.fromkeys(sizes):
        source = data[:size] if size > exact_data.shape[0] else exact_data[:size]
        median, samples = timed(
            lambda source=source: torch.linalg.eigh(source),
            repeats=args.repeats,
            warmup=1,
        )
        row = {
            "batch": int(size),
            "median_ms": median,
            "per_matrix_ms": median / size,
            "samples_ms": samples,
        }
        curve.append(row)
        print(
            f"system_curve batch={size:2d} median_ms={median:.6f} "
            f"per_matrix_ms={median / size:.6f}",
            flush=True,
        )

    subgroup = []
    for profile_index, profile in enumerate(ref._MIXED_PROFILES):
        mask = labels == profile_index
        count = int(mask.sum())
        if not count:
            continue
        matrix = data[mask].contiguous()
        median, samples = timed(
            lambda matrix=matrix: torch.linalg.eigh(matrix),
            repeats=args.repeats,
            warmup=1,
        )
        row = {
            "profile": profile,
            "batch": count,
            "median_ms": median,
            "per_matrix_ms": median / count,
            "samples_ms": samples,
        }
        subgroup.append(row)
        print(
            f"profile_system {profile:10s} batch={count:2d} "
            f"median_ms={median:.6f} per_matrix_ms={median / count:.6f}",
            flush=True,
        )

    result = {
        "declared_seed": DECLARED_SEED,
        "actual_seed": ACTUAL_SEED,
        "profile_counts": dict(counts),
        "route_flags": flags,
        "dense_count": dense_count,
        "repeated_count": repeated_count,
        "exact_count": int(exact_data.shape[0]),
        "current_ms": current_ms,
        "current_samples_ms": current_samples,
        "system_whole_ms": system_ms,
        "system_whole_samples_ms": system_samples,
        "current_phase_ms": phases,
        "system_batch_curve": curve,
        "profile_system_curve": subgroup,
    }
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
