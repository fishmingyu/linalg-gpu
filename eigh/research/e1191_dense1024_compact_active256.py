"""E1191: reuse the bitwise compact active256 QR in dense1024 children."""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
from pathlib import Path

import torch

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.e1057_b32_publish_barrier import paired


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "8b3dc84981784625da841829bd5fe6577f7d367bb69380e2ef425ef2b345a28c"
OUTPUT = ROOT / "results/e1191_dense1024_compact_active256.json"
ORIGINAL = sub.mixed_qr_active


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


@torch.no_grad()
def candidate(matrix, *, complete, module=None):
    if (
        module is None
        and complete
        and matrix.shape[-2:] == (512, 256)
        and matrix.is_contiguous()
    ):
        return sub._lapack_active256_complete(matrix)
    return ORIGINAL(matrix, complete=complete, module=module)


@contextmanager
def patched(value):
    sub.mixed_qr_active = candidate if value else ORIGINAL
    try:
        yield
    finally:
        sub.mixed_qr_active = ORIGINAL


@torch.no_grad()
def parent(data, value):
    with patched(value):
        return sub.custom_kernel(data)


@torch.no_grad()
def capture_seed(data):
    captured = []

    def capture(matrix, *, complete, module=None):
        if complete and matrix.shape[-2:] == (512, 256):
            captured.append(matrix.detach().clone())
        return ORIGINAL(matrix, complete=complete, module=module)

    sub.mixed_qr_active = capture
    try:
        output = sub.custom_kernel(data)
        del output
        torch.cuda.synchronize()
    finally:
        sub.mixed_qr_active = ORIGINAL
    if len(captured) != 1:
        raise RuntimeError(len(captured))
    return captured[0]


@torch.no_grad()
def main():
    if digest() != EXPECTED:
        raise RuntimeError(digest())
    data = generate_input(
        60, 1024, 2, benchmark_input_seed(75342), "dense"
    )
    seed = capture_seed(data)
    baseline = ORIGINAL(seed, complete=True, module=None)
    trial = sub._lapack_active256_complete(seed)
    equality = {
        "seed_shape": list(seed.shape),
        "basis": bool(torch.equal(baseline, trial)),
        "max_abs": float((baseline - trial).abs().amax()),
    }
    checker = list(check_implementation(data, parent(data, True)))
    stage = paired(
        lambda: ORIGINAL(seed, complete=True, module=None),
        lambda: sub._lapack_active256_complete(seed),
        24,
    )
    parent_timing = None
    if checker[0] and stage["paired_saving_median_ms"] >= 0.04:
        parent_timing = paired(
            lambda: parent(data, False), lambda: parent(data, True), 32
        )
    result = {
        "experiment": "E1191 dense1024 compact active256 child QR",
        "submission_sha256": EXPECTED,
        "equality": equality,
        "checker": checker,
        "stage_timing": stage,
        "parent_timing": parent_timing,
        "submission_sha256_at_finish": digest(),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
