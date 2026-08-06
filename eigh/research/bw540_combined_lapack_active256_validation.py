"""Integrated E549 + BW537 LAPACK active256 promotion validation."""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json

import torch

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.bw537_lapack_active256_t64 import paired


EXPECTED_HASH = "4ee7e99c1fefdd8df460fa1c7a518c23e2ef6499f7c4c46a1aaa54d3ca1e3053"
ACTUAL_SEED = 780001
ROTATION_SEEDS = (17, 5907, 99173, 20260703)
PRODUCTION = sub._lapack_active256_complete


def source_hash() -> str:
    with open("submission.py", "rb") as handle:
        return hashlib.sha256(handle.read()).hexdigest()


def generic_complete(matrix: torch.Tensor) -> torch.Tensor:
    return sub.mixed_qr_active(matrix, complete=True, module=None)


@contextmanager
def completion(function):
    previous = sub._lapack_active256_complete
    sub._lapack_active256_complete = function
    try:
        yield
    finally:
        sub._lapack_active256_complete = previous


def lapack_input(seed: int) -> torch.Tensor:
    return generate_input(
        640,
        512,
        0,
        benchmark_input_seed(seed),
        "lapack_dense_even_spectrum",
    )


def parent(data: torch.Tensor, function):
    with completion(function):
        return sub.custom_kernel(data)


@torch.no_grad()
def main() -> None:
    observed = source_hash()
    if observed != EXPECTED_HASH:
        raise RuntimeError(f"source drift: {observed}")
    if torch.cuda.current_stream() != torch.cuda.default_stream():
        raise RuntimeError("validation requires the default CUDA stream")

    actual = lapack_input(ACTUAL_SEED)
    captured = {}

    def capture(matrix: torch.Tensor) -> torch.Tensor:
        captured["low"] = matrix.detach().clone()
        return PRODUCTION(matrix)

    parent(actual, capture)
    low = captured["low"]
    stage = paired(
        {
            "production": lambda: generic_complete(low),
            "candidate": lambda: PRODUCTION(low),
        },
        32,
    )
    generic_q = generic_complete(low)
    compact_q = PRODUCTION(low)
    stage["max_abs_difference"] = (generic_q - compact_q).abs().amax().item()

    actual_parent = paired(
        {
            "production": lambda: parent(actual, generic_complete),
            "candidate": lambda: parent(actual, PRODUCTION),
        },
        32,
    )
    actual_output = parent(actual, PRODUCTION)
    actual_parent["check"] = check_implementation(actual, actual_output)

    rotations = {}
    for seed in ROTATION_SEEDS:
        data = lapack_input(seed)
        output = parent(data, PRODUCTION)
        rotations[str(seed)] = check_implementation(data, output)

    result = {
        "submission_sha256": observed,
        "device": torch.cuda.get_device_name(),
        "stream": "default",
        "stage": stage,
        "parent_actual": actual_parent,
        "rotation_checks": rotations,
        "submission_modified": False,
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
