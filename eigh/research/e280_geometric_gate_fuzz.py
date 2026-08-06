"""Compare the fused moment gate against the proven eight-Walsh gate."""

from __future__ import annotations

import argparse

import torch

import submission as sub
from reference import _LAPACK_CASE_TYPES, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.e279_fused_geometric_gate import FastRoute


PROFILES = (
    "dense",
    "spectrum",
    "psd",
    "rankdef",
    "nearrank",
    "repeated",
    "clustered",
    "band",
    "rowscale",
)


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, action="append", required=True)
    parser.add_argument("--batch", type=int, default=2)
    args = parser.parse_args()
    dangerous = []
    missed_geometric = []
    state_counts = {-1: 0, 0: 0, 1: 0}
    tested = 0
    specifications = []
    for profile in PROFILES:
        for cond in (0, 1, 2, 4):
            specifications.append((profile, cond))
    specifications.extend((case, 0) for case in _LAPACK_CASE_TYPES)

    for seed_index, seed in enumerate(args.seed):
        for case_index, (case, cond) in enumerate(specifications):
            actual_seed = benchmark_input_seed(seed + 101 * case_index)
            matrix = generate_input(
                args.batch, 1024, cond, actual_seed, case
            )
            original_flags, _ = sub._e094_fused_n1024_route(matrix)
            robust = (
                sub.is_lapack_geometric_1024(matrix)
                if original_flags & 2
                else False
            )
            fast = FastRoute()
            fast_flags, _ = fast.route(matrix)
            state = int(fast.state.item())
            state_counts[state] += 1
            tested += 1
            if fast_flags != original_flags:
                raise RuntimeError(
                    f"route mismatch case={case} cond={cond} seed={seed} "
                    f"old={original_flags} new={fast_flags}"
                )
            if state == 1 and not robust and (original_flags & 2):
                dangerous.append((case, cond, seed, original_flags))
            if case == "lapack_dense_geometric_spectrum" and state != 1:
                missed_geometric.append((case, cond, seed, state, robust))
            print(
                f"seed={seed:8d} case={case:40s} cond={cond} "
                f"flags={original_flags:2d} robust={int(robust)} "
                f"state={state:2d}",
                flush=True,
            )
    print(
        f"tested={tested} states={state_counts} "
        f"dangerous={dangerous} missed_geometric={missed_geometric}",
        flush=True,
    )
    if dangerous or missed_geometric:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
