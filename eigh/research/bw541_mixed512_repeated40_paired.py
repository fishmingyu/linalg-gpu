"""Current-hash parent A/B for repeated512 seed width 76 versus 40."""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json

import torch

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.e551_mixed512_repeated40 import paired


EXPECTED_HASH = "f848cb077ce3d387fbc38e733e722272a95bc8cadb3573d6d568a32a3afa7867"
ORIGINAL = sub.mixed_repeated_krylov_eigh
ROTATION_SEEDS = (17, 5907, 99173, 20260703)


def source_hash() -> str:
    with open("submission.py", "rb") as handle:
        return hashlib.sha256(handle.read()).hexdigest()


@contextmanager
def forced_width(width: int):
    previous = sub.mixed_repeated_krylov_eigh
    sub.mixed_repeated_krylov_eigh = (
        lambda data, **_: ORIGINAL(data, seed_width=width)
    )
    try:
        yield
    finally:
        sub.mixed_repeated_krylov_eigh = previous


def mixed_input(seed: int) -> torch.Tensor:
    return generate_input(
        640, 512, 2, benchmark_input_seed(seed), "mixed"
    )


@torch.no_grad()
def parent(data: torch.Tensor, width: int):
    with forced_width(width):
        return sub.custom_kernel(data)


@torch.no_grad()
def main() -> None:
    observed = source_hash()
    if observed != EXPECTED_HASH:
        raise RuntimeError(f"source drift: {observed}")
    if torch.cuda.current_stream() != torch.cuda.default_stream():
        raise RuntimeError("validation requires the default CUDA stream")

    actual = mixed_input(770001)
    timing = paired(
        lambda: parent(actual, 76),
        lambda: parent(actual, 40),
        pairs=40,
    )
    timing["width76_check"] = check_implementation(
        actual, parent(actual, 76)
    )
    timing["width40_check"] = check_implementation(
        actual, parent(actual, 40)
    )
    rotations = {}
    for seed in ROTATION_SEEDS:
        data = mixed_input(seed)
        rotations[str(seed)] = check_implementation(
            data, parent(data, 40)
        )
    print(
        json.dumps(
            {
                "submission_sha256": observed,
                "device": torch.cuda.get_device_name(),
                "stream": "default",
                "parent": timing,
                "rotation_checks": rotations,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
