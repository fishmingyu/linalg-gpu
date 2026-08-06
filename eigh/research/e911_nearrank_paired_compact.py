"""E911: current-hash paired T192 replay for nearrank complete QR."""

from __future__ import annotations

from contextlib import contextmanager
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


EXPECTED_HASH = "c3be9baf95931906ec5690023e1bc14b5573d32cec96ce646b8b21252b0faf65"
ORIGINAL = sub.compact_wy_orthogonalize_1024x384
ROTATIONS = (17, 5907, 99173, 20260703, 271828, 314159)


def candidate_compact(module, matrix, **kwargs):
    return ORIGINAL(module, matrix, paired_replay=True, **kwargs)


@contextmanager
def patched(candidate):
    sub.compact_wy_orthogonalize_1024x384 = (
        candidate_compact if candidate else ORIGINAL
    )
    try:
        yield
    finally:
        sub.compact_wy_orthogonalize_1024x384 = ORIGINAL


def parent(data, candidate):
    with patched(candidate):
        return sub.custom_kernel(data)


def elapsed(function):
    clear_l2_cache()
    begin, end = torch.cuda.Event(True), torch.cuda.Event(True)
    begin.record()
    output = function()
    end.record()
    end.synchronize()
    value = float(begin.elapsed_time(end))
    del output
    return value


@torch.no_grad()
def main():
    digest = hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()
    if digest != EXPECTED_HASH:
        raise RuntimeError(f"source drift: {digest}")
    checks = []
    for rotation in (None, *ROTATIONS):
        declared = 770005 if rotation is None else _combine(770005, rotation)
        data = generate_input(
            60, 1024, 0, benchmark_input_seed(declared), "nearrank"
        )
        output = parent(data, True)
        torch.cuda.synchronize()
        checks.append(
            {"rotation": rotation, "checker": list(check_implementation(data, output))}
        )
    data = generate_input(
        60, 1024, 0, benchmark_input_seed(770005), "nearrank"
    )
    parent(data, False)
    parent(data, True)
    torch.cuda.synchronize()
    samples = {False: [], True: []}
    savings = []
    for pair in range(24):
        order = (False, True) if pair % 2 == 0 else (True, False)
        local = {}
        for candidate in order:
            local[candidate] = elapsed(
                lambda candidate=candidate: parent(data, candidate)
            )
            samples[candidate].append(local[candidate])
        savings.append(local[False] - local[True])
    result = {
        "experiment": "E911 nearrank paired T192 complete-QR replay",
        "submission_sha256": digest,
        "checks": checks,
        "timing": {
            "median_ms": {
                str(key): statistics.median(value)
                for key, value in samples.items()
            },
            "samples_ms": {str(k): v for k, v in samples.items()},
            "paired_savings_ms": savings,
            "median_paired_saving_ms": statistics.median(savings),
            "candidate_wins": sum(value > 0 for value in savings),
        },
    }
    path = ROOT / "results/e911_nearrank_paired_compact_c3be9baf.json"
    path.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
