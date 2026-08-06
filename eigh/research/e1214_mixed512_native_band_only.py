"""E1214: use lower-only n512 chase only for pure native-band waves."""

from contextlib import contextmanager
import hashlib
import json
from pathlib import Path

import torch

import submission as sub
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.e1057_b32_publish_barrier import paired
from research import e1212_mixed512_lower_authoritative as lower


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = lower.EXPECTED
OUTPUT = ROOT / "results/e1214_mixed512_native_band_only.json"
ORIGINAL_OWNED = sub._mixed512_owned_exact_packed
ORIGINAL_CHASE = sub._e214_band32_to_tridiagonal_n512
ROTATIONS = (17, 5907, 99173, 20260703, 3, 42, 123, 1729)


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


@torch.no_grad()
def candidate_owned(dense_exact, band_input, repair_prefix_count):
    sub._e214_band32_to_tridiagonal_n512 = (
        lower.chase if dense_exact.shape[0] == 0 else ORIGINAL_CHASE
    )
    try:
        return ORIGINAL_OWNED(dense_exact, band_input, repair_prefix_count)
    finally:
        sub._e214_band32_to_tridiagonal_n512 = ORIGINAL_CHASE


@contextmanager
def patched(value):
    sub._mixed512_owned_exact_packed = candidate_owned if value else ORIGINAL_OWNED
    try:
        yield
    finally:
        sub._mixed512_owned_exact_packed = ORIGINAL_OWNED


def parent(data, value):
    with patched(value):
        return sub.custom_kernel(data)


def matrix(rotation=None):
    declared = 770001 if rotation is None else _combine(770001, rotation)
    return generate_input(
        640, 512, 2, benchmark_input_seed(declared), "mixed"
    )


@torch.no_grad()
def main():
    if digest() != EXPECTED:
        raise RuntimeError(digest())
    data = matrix()
    output = parent(data, True)
    checker = list(check_implementation(data, output))
    timing = paired(
        lambda: parent(data, False), lambda: parent(data, True), 40
    )
    rotations = []
    for rotation in ROTATIONS:
        rotated = matrix(rotation)
        result = parent(rotated, True)
        rotations.append(
            {
                "rotation": rotation,
                "checker": list(check_implementation(rotated, result)),
            }
        )
        print(rotation, rotations[-1]["checker"][0], flush=True)
    result = {
        "experiment": "E1214 mixed512 native-band-only lower chase",
        "submission_sha256": EXPECTED,
        "checker": checker,
        "parent_timing": timing,
        "rotations": rotations,
        "passed": sum(row["checker"][0] for row in rotations),
        "total": len(rotations),
        "submission_sha256_at_finish": digest(),
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
