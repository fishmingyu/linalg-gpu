"""Resolve the two long-sweep outliers in E546's polar convergence domain."""

from __future__ import annotations

import torch

from reference import check_implementation, generate_input
import research.e542_mixed1024_tri_polar as candidate


@torch.no_grad()
def main():
    seeds = (770044, 2026792, 2550437)
    candidate.POLAR_PRECISION = "high"
    for tri_steps, polar_steps in ((42, 1), (48, 1), (56, 1), (42, 2)):
        candidate.TRI_STEPS = tri_steps
        candidate.POLAR_STEPS = polar_steps
        for seed in seeds:
            data = generate_input(60, 1024, 2, seed, "mixed")
            *_, exact, _, _ = candidate.masks(data)
            local = data[exact].contiguous()
            if seed == seeds[0]:
                median, samples = candidate.timed(
                    lambda: candidate.owned_exact(local), repeats=5
                )
                print(
                    f"tri={tri_steps} polar={polar_steps} "
                    f"median={median:.4f} samples={samples}",
                    flush=True,
                )
            output = candidate.owned_exact(local)
            print(
                f"tri={tri_steps} polar={polar_steps} seed={seed} "
                f"check={check_implementation(local, output)}",
                flush=True,
            )


if __name__ == "__main__":
    main()
