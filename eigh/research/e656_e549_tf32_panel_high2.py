"""Robustness and parent gate for TF32 panel replay plus two TF32 polar steps."""

from __future__ import annotations

import contextlib
import hashlib
import json
from pathlib import Path
import statistics

import torch

import submission as sub
from reference import check_implementation
from research import e655_e549_tf32_panel_polish as base
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
EXPECTED_HASH = "f00baf90c513f060726f1beccf3ff978bf0deda1938eedc49cc0c03dc018eba9"
ROTATIONS = (17, 5907, 99173, 20260703)
EXTRA = (0, 1, 2, 3, 7, 15, 255, 256, 257, 65535, 65536, 65537)
ORIGINAL_BACK = sub.dense_panel_backtransform


def source_hash():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


@torch.no_grad()
def candidate_back(q, panels, *, precision="highest"):
    q = base.tf32_backtransform(q, panels, polar_steps=0)
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("high")
    try:
        for _ in range(2):
            gram = q.mT @ q
            gram.mul_(-0.5)
            gram.diagonal(dim1=-2, dim2=-1).add_(1.5)
            q = q @ gram
    finally:
        torch.set_float32_matmul_precision(previous)
    return q


@contextlib.contextmanager
def variant(candidate):
    sub.dense_panel_backtransform = candidate_back if candidate else ORIGINAL_BACK
    try:
        yield
    finally:
        sub.dense_panel_backtransform = ORIGINAL_BACK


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
    savings = []
    for index in range(pairs):
        order = tuple(functions) if index % 2 == 0 else tuple(reversed(functions))
        row = {}
        for name in order:
            row[name] = elapsed(functions[name])
            samples[name].append(row[name])
        savings.append(row["production"] - row["candidate"])
    return {
        "median_ms": {
            name: statistics.median(values) for name, values in samples.items()
        },
        "paired_saving_ms": statistics.median(savings),
        "wins": sum(value > 0 for value in savings),
        "pairs": pairs,
        "samples_ms": samples,
        "paired_savings_ms": savings,
    }


@torch.no_grad()
def main():
    if source_hash() != EXPECTED_HASH:
        raise RuntimeError(f"source drift: {source_hash()}")
    seeds = ROTATIONS + EXTRA
    checks = []
    for seed in seeds:
        matrix = base.matrix_for(seed)
        output = parent(matrix, True)
        checker = check_implementation(matrix, output)
        checks.append({"seed": seed, "checker": checker})
        print(seed, checker, flush=True)
        if not checker[0]:
            break
    all_pass = len(checks) == len(seeds) and all(
        row["checker"][0] for row in checks
    )
    timing = None
    if all_pass:
        actual = base.matrix_for()
        timing = paired(
            {
                "production": lambda: parent(actual, False),
                "candidate": lambda: parent(actual, True),
            },
            32,
        )
    result = {
        "experiment": "E656 E549 TF32 panel replay plus high2 polar",
        "source_hash": EXPECTED_HASH,
        "checks": checks,
        "all_pass": all_pass,
        "parent32": timing,
        "promote": bool(
            all_pass
            and timing is not None
            and timing["paired_saving_ms"] > 0.2
            and timing["wins"] >= 24
        ),
        "source_hash_after": source_hash(),
    }
    (ROOT / "results/e656_e549_tf32_panel_high2.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )
    print(json.dumps({
        "all_pass": all_pass,
        "parent32": timing,
        "promote": result["promote"],
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
