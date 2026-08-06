"""Validate/benchmark the uniform inner-Newton TF32 E083 candidate."""

from __future__ import annotations

import argparse
import statistics

import torch

import submission as sub
from reference import check_implementation, generate_input
from research.test_dense512_ablations import split_variant
from utils import clear_l2_cache


ORIGINAL_SPLIT = sub._e083_split320


def candidate_split(projected: torch.Tensor):
    return split_variant(projected, inner_newton_precision="high")


def install(candidate: bool) -> None:
    sub._e083_split320 = candidate_split if candidate else ORIGINAL_SPLIT


def benchmark(data: torch.Tensor, candidate: bool, repeats: int) -> list[float]:
    install(candidate)
    sub.custom_kernel(data)
    torch.cuda.synchronize()
    measurements = []
    for _ in range(repeats):
        clear_l2_cache()
        begin = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        begin.record()
        sub.custom_kernel(data)
        end.record()
        torch.cuda.synchronize()
        measurements.append(begin.elapsed_time(end))
    return measurements


def official(repeats: int) -> None:
    # eval.py increments benchmark seed 1029 before materializing data_list.
    data = generate_input(batch=640, n=512, cond=2, seed=1071, case="dense")
    install(True)
    output = sub.custom_kernel(data.clone())
    torch.cuda.synchronize()
    passed, message = check_implementation(data, output)
    print(f"official_candidate_passed={passed} {message}")
    baseline = benchmark(data, False, repeats)
    candidate = benchmark(data, True, repeats)
    base_median = statistics.median(baseline)
    cand_median = statistics.median(candidate)
    print(f"official_baseline_ms={base_median:.4f} timings={baseline}")
    print(f"official_candidate_ms={cand_median:.4f} timings={candidate}")
    print(f"official_speedup={(base_median / cand_median - 1.0) * 100.0:.3f}%")


def sweep(batch: int) -> None:
    seeds = (113, 509, 947, 1423, 2029, 3011, 4093)
    failures = []
    cases = 0
    install(True)
    for cond in (1, 2, 3):
        for seed in seeds:
            data = generate_input(
                batch=batch, n=512, cond=cond, seed=seed, case="dense"
            )
            output = sub.custom_kernel(data.clone())
            torch.cuda.synchronize()
            passed, message = check_implementation(data, output)
            cases += 1
            print(f"cond={cond} seed={seed} batch={batch} passed={passed} {message}")
            if not passed:
                failures.append((cond, seed, message))
            del data, output
    print(f"sweep_cases={cases} failures={len(failures)}")
    if failures:
        raise SystemExit(1)


def sweep_core(batch: int) -> None:
    # Twenty-one independent cond2 inputs directly exercise the changed core.
    seeds = tuple(101 + 226 * index for index in range(21))
    failures = []
    install(True)
    for seed in seeds:
        data = generate_input(batch=batch, n=512, cond=2, seed=seed, case="dense")
        output = sub._e083_dense512(data.clone())
        torch.cuda.synchronize()
        passed, message = check_implementation(data, output)
        print(f"core cond=2 seed={seed} batch={batch} passed={passed} {message}")
        if not passed:
            failures.append((seed, message))
        del data, output
    print(f"core_sweep_cases={len(seeds)} failures={len(failures)}")
    if failures:
        raise SystemExit(1)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "mode", choices=("official", "sweep", "core", "all"), default="all"
    )
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--sweep-batch", type=int, default=32)
    args = parser.parse_args()
    try:
        if args.mode in ("official", "all"):
            official(args.repeats)
        if args.mode in ("sweep", "all"):
            sweep(args.sweep_batch)
        if args.mode in ("core", "all"):
            sweep_core(args.sweep_batch)
    finally:
        install(False)


if __name__ == "__main__":
    main()
