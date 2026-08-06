"""Correctness rotations and evaluator-semantic A/B for E236 composite."""

from __future__ import annotations

import torch

import eval as eigh_eval
import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.e236_mixed512_composite import variant


SEEDS = (
    17,
    5907,
    99173,
    20260703,
    314159,
    675891,
    1234567,
    9876543,
)


@torch.no_grad()
def main():
    with variant(dual=True, wy=True, sign19=True):
        for declared_seed in SEEDS:
            actual_seed = benchmark_input_seed(declared_seed)
            data = generate_input(640, 512, 2, actual_seed, "mixed")
            output = sub.custom_kernel(data)
            good, message = check_implementation(data, output)
            print(
                f"seed={declared_seed} actual={actual_seed} "
                f"correct={good} {message}",
                flush=True,
            )
            if not good:
                raise RuntimeError(message)

    args = {
        "batch": 640,
        "n": 512,
        "cond": 2,
        "case": "mixed",
        "seed": 770001,
    }
    case = eigh_eval.TestCase(
        args=args,
        spec="; ".join(f"{key}: {value}" for key, value in args.items()),
    )
    baseline = eigh_eval._run_single_benchmark(
        case, recheck=False, max_repeats=12, max_time_ns=2.0e9
    )
    print(f"evaluator_baseline={baseline}", flush=True)
    with variant(dual=True, wy=True, sign19=True):
        candidate = eigh_eval._run_single_benchmark(
            case, recheck=False, max_repeats=12, max_time_ns=2.0e9
        )
    print(f"evaluator_candidate={candidate}", flush=True)
    if isinstance(baseline, eigh_eval.Stats) and isinstance(
        candidate, eigh_eval.Stats
    ):
        print(
            f"baseline_mean_ms={baseline.mean / 1e6:.6f} "
            f"candidate_mean_ms={candidate.mean / 1e6:.6f} "
            f"speedup={baseline.mean / candidate.mean:.5f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
