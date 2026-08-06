"""E809: strict parent A/B for the integrated n320 quintic sign tail."""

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


EXPECTED_HASH = "20417ca79395b6cb65a83ac44c14e8ca78fdf367994845dd479002883c1f9e63"
OUTPUT = ROOT / "results/e809_dense512_quintic_parent_ab.json"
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
    data = generate_input(640, 512, 2, benchmark_input_seed(1029), "dense")
    old_output = call(data, False)
    new_output = call(data, True)
    call(data, False); call(data, True); call(data, True); call(data, False)
    torch.cuda.synchronize()
    old_samples, new_samples, savings = [], [], []
    for index in range(24):
        order = ((False, False), (True, True))
        if index & 1:
            order = tuple(reversed(order))
        pair = {}
        for label, candidate in order:
            pair[label] = elapsed(lambda c=candidate: call(data, c))
        old_samples.append(pair[False]); new_samples.append(pair[True])
        savings.append(pair[False] - pair[True])
    result = {
        "experiment": "E809 dense512 integrated quintic parent A/B",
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
        "submission_sha256_at_finish": source_hash(),
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
