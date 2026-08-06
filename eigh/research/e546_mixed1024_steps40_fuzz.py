"""Forty-seed robustness screen for E544's mixed1024 exact core."""

from __future__ import annotations

import torch

from reference import check_implementation, generate_input
import research.e542_mixed1024_tri_polar as candidate


@torch.no_grad()
def main():
    candidate.POLAR_PRECISION = "high"
    candidate.TRI_STEPS = 42
    candidate.POLAR_STEPS = 2
    failures = []
    worst_orth = 0.0
    for index in range(40):
        seed = 770044 + 104729 * index
        data = generate_input(60, 1024, 2, seed, "mixed")
        try:
            *_, exact, _, _ = candidate.masks(data)
            local = data[exact].contiguous()
            good, message = check_implementation(
                local, candidate.owned_exact(local)
            )
        except Exception as error:
            good = False
            message = f"{type(error).__name__}: {error}"
        if not good:
            failures.append((seed, message))
            print(f"FAIL seed={seed} {message}", flush=True)
        elif index % 5 == 0:
            print(f"progress={index + 1}/40 seed={seed} {message}", flush=True)
    print(f"passed={40 - len(failures)}/40 failures={failures}")
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
