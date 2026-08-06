"""Secret-like fuzz for the spectrum complete-QR complement fusion."""

from __future__ import annotations

import torch

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.e269_mixed512_spectrum_complete_qr import policy


SEEDS = (
    17, 5907, 99173, 20260703, 314159, 675891,
    770001, 1234567, 998244353, 42424242, 8675309, 27182818,
)


@torch.no_grad()
def check_case(batch: int, cond: int, declared_seed: int) -> bool:
    seed = benchmark_input_seed(declared_seed)
    matrix = generate_input(batch, 512, cond, seed, "mixed")
    with policy("both_cqr"):
        output = sub.custom_kernel(matrix)
    good, message = check_implementation(matrix, output)
    masks = sub.mixed_profile_masks(matrix)
    counts = {name: int(mask.sum()) for name, mask in masks.items()}
    print(
        f"batch={batch} cond={cond} declared={declared_seed} actual={seed} "
        f"counts={counts} correct={good} {message}",
        flush=True,
    )
    return good


@torch.no_grad()
def main() -> None:
    failures = 0
    for seed in SEEDS:
        failures += int(not check_case(640, 2, seed))
    for cond in (0, 1, 2, 4):
        for seed in SEEDS[:6]:
            failures += int(not check_case(32, cond, seed))
    print(f"fuzz_summary failures={failures}/{len(SEEDS) + 24}")


if __name__ == "__main__":
    main()
