"""Wide parent gate for E658's clustered1024 second CQR repair."""

from __future__ import annotations

import contextlib
import hashlib
import json
from pathlib import Path
import statistics

import torch

import submission as sub
from reference import check_implementation
from research import e658_clustered1024_range_repair as exp
from research import e655_e549_tf32_panel_polish as inputs
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
EXPECTED_HASH = "f00baf90c513f060726f1beccf3ff978bf0deda1938eedc49cc0c03dc018eba9"
SEEDS = (
    0, 1, 2, 3, 7, 15, 17, 255, 256, 257,
    5907, 65535, 65536, 65537, 99173, 20260703,
)
ORIGINAL = sub._e549_clustered1024


def source_hash():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


@contextlib.contextmanager
def variant(candidate):
    sub._e549_clustered1024 = (
        (lambda matrix: exp.candidate(matrix, 1, True))
        if candidate else ORIGINAL
    )
    try:
        yield
    finally:
        sub._e549_clustered1024 = ORIGINAL


@torch.no_grad()
def parent(matrix, candidate):
    with variant(candidate):
        return sub.custom_kernel(matrix)


def elapsed(function):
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


def paired(functions, pairs):
    for function in functions.values():
        function()
    torch.cuda.synchronize()
    samples = {name: [] for name in functions}
    deltas = []
    for index in range(pairs):
        order = tuple(functions) if index % 2 == 0 else tuple(reversed(functions))
        row = {}
        for name in order:
            row[name] = elapsed(functions[name])
            samples[name].append(row[name])
        deltas.append(row["production"] - row["candidate"])
    return {
        "median_ms": {
            name: statistics.median(values) for name, values in samples.items()
        },
        "paired_delta_ms": statistics.median(deltas),
        "candidate_faster": sum(value > 0 for value in deltas),
        "pairs": pairs,
        "samples_ms": samples,
    }


@torch.no_grad()
def main():
    if source_hash() != EXPECTED_HASH:
        raise RuntimeError(f"source drift: {source_hash()}")
    checks = []
    for seed in SEEDS:
        matrix = inputs.matrix_for(seed)
        output = parent(matrix, True)
        checker = check_implementation(matrix, output)
        checks.append({"seed": seed, "checker": checker})
        print(seed, checker, flush=True)
        if not checker[0]:
            break
    all_pass = len(checks) == len(SEEDS) and all(
        row["checker"][0] for row in checks
    )
    timing = None
    if all_pass:
        actual = inputs.matrix_for()
        timing = paired(
            {
                "production": lambda: parent(actual, False),
                "candidate": lambda: parent(actual, True),
            },
            32,
        )
    result = {
        "experiment": "E659 clustered1024 second CQR wide gate",
        "source_hash": EXPECTED_HASH,
        "checks": checks,
        "all_pass": all_pass,
        "parent32": timing,
        "promote_for_robustness": all_pass,
        "source_hash_after": source_hash(),
    }
    (ROOT / "results/e659_clustered1024_repair_wide.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )
    print(json.dumps({
        "all_pass": all_pass,
        "parent32": timing,
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
