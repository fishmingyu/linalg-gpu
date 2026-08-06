"""E810: use a corrected quintic to remove one LAPACK child sign GEMM."""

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
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


EXPECTED_HASH = "3adfba442632b9f3542705181ce7373721b8e2b4aa37ce97116b0cdf80376ae1"
OUTPUT = ROOT / "results/e810_lapack_quintic_parent_ab.json"
QUINTIC = sub._quintic_sign_corrected_step


def source_hash() -> str:
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def old_two_cubics(sign, **_):
    for _ in range(2):
        square = torch.bmm(sign, sign)
        sign = torch.baddbmm(sign, sign, square, beta=1.5, alpha=-0.5)
    return sign


@contextlib.contextmanager
def patched(candidate: bool):
    sub._quintic_sign_corrected_step = QUINTIC if candidate else old_two_cubics
    try:
        yield
    finally:
        sub._quintic_sign_corrected_step = QUINTIC


@torch.no_grad()
def call(data, candidate: bool):
    with patched(candidate):
        return sub.custom_kernel(data)


def matrix_for(rotation: int | None = None):
    declared = 780001 if rotation is None else _combine(780001, rotation)
    return generate_input(
        640,
        512,
        0,
        benchmark_input_seed(declared),
        "lapack_dense_even_spectrum",
    )


def elapsed(function) -> float:
    clear_l2_cache()
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    begin.record(); output = function(); end.record(); end.synchronize()
    value = float(begin.elapsed_time(end)); del output
    return value


@torch.no_grad()
def main() -> None:
    if source_hash() != EXPECTED_HASH:
        raise RuntimeError(f"source drift: {source_hash()}")
    data = matrix_for()
    old_output = call(data, False)
    new_output = call(data, True)
    call(data, False); call(data, True); call(data, True); call(data, False)
    torch.cuda.synchronize()
    old_samples, new_samples, savings = [], [], []
    for index in range(20):
        order = ((False, False), (True, True))
        if index & 1:
            order = tuple(reversed(order))
        pair = {}
        for label, candidate in order:
            pair[label] = elapsed(lambda c=candidate: call(data, c))
        old_samples.append(pair[False]); new_samples.append(pair[True])
        savings.append(pair[False] - pair[True])
    rotations = []
    for rotation in (17, 5907, 99173, 20260703, 271828, 314159, 1618033):
        rotated = matrix_for(rotation)
        checker = list(check_implementation(rotated, call(rotated, True)))
        rotations.append({"rotation": rotation, "checker": checker})
        print(rotation, checker, flush=True)
        if not checker[0]:
            break
    result = {
        "experiment": "E810 LAPACK child quintic sign tail",
        "submission_sha256": EXPECTED_HASH,
        "old_checker": list(check_implementation(data, old_output)),
        "new_checker": list(check_implementation(data, new_output)),
        "old_median_ms": statistics.median(old_samples),
        "new_median_ms": statistics.median(new_samples),
        "paired_saving_median_ms": statistics.median(savings),
        "new_wins": sum(value > 0 for value in savings),
        "old_samples_ms": old_samples,
        "new_samples_ms": new_samples,
        "paired_savings_ms": savings,
        "rotations": rotations,
        "submission_sha256_at_finish": source_hash(),
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
