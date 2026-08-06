"""Sweep tridiagonal bisection steps after batch-wide polar repair."""

from __future__ import annotations

import torch

from reference import check_implementation, generate_input
import research.e542_mixed1024_tri_polar as base


@torch.no_grad()
def main():
    seeds = (
        770044,
        874773,
        979502,
        1084231,
        1188960,
        1293689,
        1398418,
        1503147,
        1607876,
        1712605,
        1817334,
        1922063,
    )
    base.POLAR_PRECISION = "high"
    for steps in (38, 40, 41):
        base.TRI_STEPS = steps
        failures = 0
        for seed in seeds:
            data = generate_input(60, 1024, 2, seed, "mixed")
            if seed == seeds[0]:
                median, samples = base.timed(
                    lambda: base.candidate(data), repeats=5
                )
                print(
                    f"steps={steps} median={median:.4f} samples={samples}",
                    flush=True,
                )
            output = base.candidate(data)
            good, message = check_implementation(data, output)
            if not good:
                failures += 1
                print(
                    f"steps={steps} seed={seed} FAIL {message}",
                    flush=True,
                )
        print(f"steps={steps} failures={failures}/12", flush=True)


if __name__ == "__main__":
    main()
