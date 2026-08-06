"""E799: fuse the large LAPACK-even n256 child pointwise boundaries."""

from __future__ import annotations

import contextlib
import hashlib
import json
from pathlib import Path
import statistics
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


EXPECTED_HASH = "41b8d1281db3d177b72277cdf0210aa7d0511e2d79dff1e447d0c701451d6cd1"
OUTPUT = ROOT / "results/e804_lapack_child_safe_shift_fusion.json"
FUSED_SHIFT = sub._lapack_child_shift_scale
FUSED_PROJECTOR = sub._lapack_child_projector


def source_hash() -> str:
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def old_shift(matrix, center, radius):
    batch, n, _ = matrix.shape
    eye = torch.eye(n, device=matrix.device).expand(batch, -1, -1)
    return (matrix - center[:, None, None] * eye) / radius[:, None, None]


def old_projector(sign):
    batch, n, _ = sign.shape
    eye = torch.eye(n, device=sign.device).expand(batch, -1, -1)
    return 0.5 * (eye - sign)


@contextlib.contextmanager
def patched(candidate: bool):
    sub._lapack_child_shift_scale = FUSED_SHIFT if candidate else old_shift
    sub._lapack_child_projector = FUSED_PROJECTOR if candidate else old_projector
    try:
        yield
    finally:
        sub._lapack_child_shift_scale = FUSED_SHIFT
        sub._lapack_child_projector = FUSED_PROJECTOR


@torch.no_grad()
def call(data, candidate: bool):
    with patched(candidate):
        return sub.custom_kernel(data)


def elapsed(function) -> float:
    clear_l2_cache()
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    begin.record()
    output = function()
    end.record()
    end.synchronize()
    value = float(begin.elapsed_time(end))
    del output
    return value


def main() -> None:
    if source_hash() != EXPECTED_HASH:
        raise RuntimeError(f"source drift: {source_hash()}")
    data = generate_input(
        640, 512, 0, benchmark_input_seed(780001), "lapack_dense_even_spectrum"
    )
    old_output = call(data, False)
    new_output = call(data, True)
    old_checker = list(check_implementation(data, old_output))
    new_checker = list(check_implementation(data, new_output))
    old_samples, new_samples, savings = [], [], []
    call(data, False); call(data, True); call(data, True); call(data, False)
    torch.cuda.synchronize()
    for index in range(20):
        order = ((False, False), (True, True))
        if index & 1:
            order = tuple(reversed(order))
        row = {}
        for label, candidate in order:
            row[label] = elapsed(lambda c=candidate: call(data, c))
        old_samples.append(row[False])
        new_samples.append(row[True])
        savings.append(row[False] - row[True])
    result = {
        "experiment": "E804 LAPACK child safe shift plus projector fusion",
        "submission_sha256": EXPECTED_HASH,
        "old_checker": old_checker,
        "new_checker": new_checker,
        "vectors_bitwise": bool(torch.equal(old_output[0], new_output[0])),
        "values_bitwise": bool(torch.equal(old_output[1], new_output[1])),
        "old_median_ms": statistics.median(old_samples),
        "new_median_ms": statistics.median(new_samples),
        "paired_saving_median_ms": statistics.median(savings),
        "new_wins": sum(value > 0 for value in savings),
        "old_samples_ms": old_samples,
        "new_samples_ms": new_samples,
        "paired_savings_ms": savings,
        "submission_sha256_at_finish": source_hash(),
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
