"""Reuse the production mixed-dense direct n320 backend for dense512."""

from __future__ import annotations

import contextlib
import hashlib
import json
from pathlib import Path
import statistics

import torch

import submission as sub
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
EXPECTED_HASH = "4dc2a908b7d55e96a233c72fc714db4acdf4db8cbe240698d4860319f691cae7"
ORIGINAL = sub._e083_dense512
ROTATIONS = (None, 17, 5907, 99173, 20260703)


def source_hash() -> str:
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


@torch.no_grad()
def candidate(data: torch.Tensor):
    vectors, values = sub.mixed_dense_fast(data)
    failed = ~sub._e083_finite_rows(vectors, values)
    if not bool(failed.any().item()):
        return vectors, values
    # Preserve the complete production recovery hierarchy on only the rows
    # for which direct n320 inverse iteration became nonfinite.
    safe_vectors, safe_values = ORIGINAL(data[failed].contiguous())
    vectors = vectors.clone()
    values = values.clone()
    vectors[failed] = safe_vectors
    values[failed] = safe_values
    return vectors, values


@contextlib.contextmanager
def variant(use_candidate: bool):
    sub._e083_dense512 = candidate if use_candidate else ORIGINAL
    try:
        yield
    finally:
        sub._e083_dense512 = ORIGINAL


@torch.no_grad()
def parent(data: torch.Tensor, use_candidate: bool):
    with variant(use_candidate):
        return sub.custom_kernel(data)


def matrix(rotation=None):
    declared = 1029 if rotation is None else _combine(1029, rotation)
    return generate_input(
        640, 512, 2, benchmark_input_seed(declared), "dense"
    )


def elapsed(function):
    clear_l2_cache()
    begin = torch.cuda.Event(True)
    end = torch.cuda.Event(True)
    begin.record()
    output = function()
    end.record()
    end.synchronize()
    return float(begin.elapsed_time(end)), output


def paired(data, pairs=32):
    old = lambda: parent(data, False)
    new = lambda: parent(data, True)
    old(); new(); new(); old(); torch.cuda.synchronize()
    old_samples, new_samples, savings = [], [], []
    for index in range(pairs):
        order = (("old", old), ("new", new))
        if index & 1:
            order = tuple(reversed(order))
        row = {}
        for name, function in order:
            row[name], _ = elapsed(function)
        old_samples.append(row["old"])
        new_samples.append(row["new"])
        savings.append(row["old"] - row["new"])
    return {
        "old_ms": statistics.median(old_samples),
        "new_ms": statistics.median(new_samples),
        "saving_ms": statistics.median(savings),
        "wins": sum(value > 0 for value in savings),
        "pairs": pairs,
        "old_samples": old_samples,
        "new_samples": new_samples,
        "savings": savings,
    }


@torch.no_grad()
def main():
    if source_hash() != EXPECTED_HASH:
        raise RuntimeError(f"source drift: {source_hash()}")
    checks = []
    for rotation in ROTATIONS:
        data = matrix(rotation)
        output = parent(data, True)
        check = check_implementation(data, output)
        checks.append({"rotation": rotation, "check": check})
        print("check", rotation, check, flush=True)
    data = matrix()
    timing = paired(data)
    result = {
        "experiment": "E696 dense512 direct320 backend reuse",
        "source_hash": source_hash(),
        "checks": checks,
        "parent32": timing,
        "decision": (
            "PROMOTE" if all(row["check"][0] for row in checks)
            and timing["saving_ms"] >= 0.3 and timing["wins"] >= 24
            else "NO_GO"
        ),
    }
    print(json.dumps(result, indent=2), flush=True)
    (ROOT / "results/e696_dense512_direct320_reuse.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
