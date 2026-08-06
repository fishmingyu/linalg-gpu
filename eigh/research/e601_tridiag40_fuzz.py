"""E601: forty-seed exact-core correctness screen for step40/two-polar."""

from __future__ import annotations

from pathlib import Path
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import submission as sub
from reference import check_implementation, generate_input
from research.e599_tridiag1024_step_sweep import solve
from research.e600_tridiag36_parent_fuzz import exact_mask


@torch.no_grad()
def main() -> None:
    original = sub._e549_tridiag_solve1024
    failures = []
    try:
        sub._e549_tridiag_solve1024 = lambda matrix: solve(matrix, 40)
        for index in range(40):
            seed = 770044 + 104729 * index
            data = generate_input(60, 1024, 2, seed, "mixed")
            exact = data[exact_mask(data)].contiguous()
            output = sub._e549_owned_exact1024(exact)
            good, message = check_implementation(exact, output)
            print(
                {"index": index, "seed": seed, "batch": exact.shape[0],
                 "good": bool(good), "message": message},
                flush=True,
            )
            if not good:
                failures.append((seed, message))
    finally:
        sub._e549_tridiag_solve1024 = original
    print(
        {"passed": 40 - len(failures), "total": 40,
         "failures": failures},
        flush=True,
    )
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
