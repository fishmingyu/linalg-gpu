"""Validate selective Gram precision schedules for the dense n=2048 route.

This is a research-only driver.  It calls the same recursive solver and leaf
used by ``submission.py`` while replacing only its CQR precision policy.
"""

from __future__ import annotations

import argparse
import statistics

import torch

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed


def _orthogonalizer(policy: str):
    root_calls = 0
    child_calls = 0

    def orthogonalize(matrix: torch.Tensor, **kwargs) -> torch.Tensor:
        nonlocal root_calls, child_calls
        rank = matrix.shape[-1]
        if rank == 1024:
            precision = "high" if policy == "all_high" else (
                "highest"
                if policy == "baseline" or root_calls == 0
                else "high"
            )
            root_calls += 1
            return sub.cholesky_orthonormalize(
                matrix, gram_precision=precision, **kwargs
            )
        if rank == 512:
            precision = "high" if policy == "all_high" else (
                "highest"
                if policy != "root_child" or child_calls == 0
                else "high"
            )
            child_calls += 1
            return sub._e084_cholesky_orthonormalize512(
                matrix, gram_precision=precision, **kwargs
            )
        return sub.cholesky_orthonormalize(matrix, **kwargs)

    return orthogonalize


@torch.no_grad()
def solve(data: torch.Tensor, policy: str):
    return sub.spectral_split_eigh_2048(
        data,
        sign_iterations=3,
        range_iterations=8,
        reorthogonalize_every=4,
        lanczos_steps=3,
        split_levels=2,
        child_sign_iterations=5,
        child_range_iterations=8,
        child_lanczos_steps=3,
        child_boundary_width=0,
        boundary_width=0,
        newton_steps=1,
        rayleigh_values=True,
        low_precision_sign=True,
        asymmetric_high_iterations=1,
        asymmetric_direct_complement=False,
        asymmetric_normalize_high=False,
        orthogonalize_fn=_orthogonalizer(policy),
        leaf_solver=sub._large_dense_owned_exact512_no_repair,
    )


def time_policy(data: torch.Tensor, policy: str, repeats: int) -> list[float]:
    for _ in range(3):
        solve(data, policy)
    torch.cuda.synchronize()
    samples = []
    for _ in range(repeats):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        solve(data, policy)
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end))
    return samples


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--policies",
        nargs="+",
        choices=("baseline", "root", "root_child", "all_high"),
        default=("baseline", "root", "root_child"),
    )
    parser.add_argument("--seed-count", type=int, default=12)
    parser.add_argument("--repeats", type=int, default=7)
    args = parser.parse_args()

    # Include the official benchmark input first, then deterministic rotations.
    evaluator_seeds = [benchmark_input_seed(224466)] + [
        benchmark_input_seed(224466 + 7919 * index)
        for index in range(1, args.seed_count)
    ]
    for policy in args.policies:
        failures = 0
        for index, seed in enumerate(evaluator_seeds):
            data = generate_input(8, 2048, 1, seed, "dense")
            vectors, values = solve(data, policy)
            good, message = check_implementation(data, (vectors, values))
            status = "pass" if good else "FAIL"
            print(
                f"policy={policy:10s} seed={seed:9d} {status} {message}",
                flush=True,
            )
            failures += int(not good)
            del data, vectors, values
        if failures:
            print(f"policy={policy} failures={failures}; timing skipped")
            continue

        seed = evaluator_seeds[0]
        data = generate_input(8, 2048, 1, seed, "dense")
        samples = time_policy(data, policy, args.repeats)
        print(
            f"policy={policy:10s} timing_ms="
            f"median={statistics.median(samples):.4f} "
            f"mean={statistics.fmean(samples):.4f} "
            f"min={min(samples):.4f} samples={samples}",
            flush=True,
        )


if __name__ == "__main__":
    main()
