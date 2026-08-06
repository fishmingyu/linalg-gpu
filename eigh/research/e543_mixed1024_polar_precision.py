"""Sweep matmul precision for the batch-wide tridiagonal polar repair."""

from __future__ import annotations

import torch

from reference import check_implementation, generate_input
import research.e542_mixed1024_tri_polar as base


@torch.no_grad()
def main():
    seeds = (770044, 874773, 1084231, 1398418, 1503147, 1607876)
    for precision in ("highest", "high", "medium"):
        base.POLAR_PRECISION = precision
        for seed in seeds:
            data = generate_input(60, 1024, 2, seed, "mixed")
            if seed == seeds[0]:
                median, samples = base.timed(lambda: base.candidate(data))
                print(
                    f"precision={precision} median={median:.4f} "
                    f"samples={samples}",
                    flush=True,
                )
            output = base.candidate(data)
            print(
                f"precision={precision} seed={seed} "
                f"check={check_implementation(data, output)}",
                flush=True,
            )


if __name__ == "__main__":
    main()
