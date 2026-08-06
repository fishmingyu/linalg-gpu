"""Ablate individual root CQR checkpoints in the dense1024 parent."""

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
EXPECTED_HASH = "3104f2f4fb026a5e649568bf6e438c8b573ad50008c0a87d37e970666f6a6c54"
ORIGINAL = sub._e084_cholesky_orthonormalize512
QR_MODULE = None


def source_hash():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def matrix_for(global_seed=None):
    declared = 75342
    if global_seed is not None:
        declared = _combine(declared, global_seed)
    return generate_input(60, 1024, 2, benchmark_input_seed(declared))


def cheap(matrix, kind):
    if kind == "normalize":
        return sub.normalize_columns_(matrix)
    if kind == "newton":
        gram = matrix.mT @ matrix
        gram.mul_(-0.5)
        gram.diagonal(dim1=-2, dim2=-1).add_(1.5)
        return matrix @ gram
    if kind == "complete_qr":
        raise RuntimeError("complete_qr is handled by the call-pair wrapper")
    raise ValueError(kind)


@contextlib.contextmanager
def variant(target, kind):
    calls = {"value": 0}
    state = {"complete": None}

    def wrapped(matrix, **kwargs):
        index = calls["value"]
        calls["value"] += 1
        if kind == "complete_qr" and index == target:
            state["complete"] = sub.compact_wy_orthogonalize_1024x384(
                QR_MODULE,
                matrix.contiguous(),
                complete=True,
                newton_steps=0,
            )
            return state["complete"][:, :, :512]
        if kind == "complete_qr" and index == target + 1:
            return state["complete"][:, :, 512:]
        if index == target:
            return cheap(matrix, kind)
        return ORIGINAL(matrix, **kwargs)

    sub._e084_cholesky_orthonormalize512 = wrapped
    try:
        yield
    finally:
        sub._e084_cholesky_orthonormalize512 = ORIGINAL


@torch.no_grad()
def parent(matrix, candidate=None):
    if candidate is None:
        return sub.custom_kernel(matrix)
    with variant(*candidate):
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


def paired(matrix, candidate, pairs=16):
    old = lambda: parent(matrix)
    new = lambda: parent(matrix, candidate)
    old(); new(); new(); old(); torch.cuda.synchronize()
    production, trial, savings = [], [], []
    for index in range(pairs):
        order = (("old", old), ("new", new)) if index % 2 == 0 else (("new", new), ("old", old))
        row = {}
        for name, function in order:
            row[name] = elapsed(function)
        production.append(row["old"])
        trial.append(row["new"])
        savings.append(row["old"] - row["new"])
    return {
        "production_ms": statistics.median(production),
        "candidate_ms": statistics.median(trial),
        "paired_saving_ms": statistics.median(savings),
        "wins": sum(value > 0 for value in savings),
        "pairs": pairs,
        "production_samples": production,
        "candidate_samples": trial,
    }


@torch.no_grad()
def main():
    global QR_MODULE
    if source_hash() != EXPECTED_HASH:
        raise RuntimeError(f"source drift: {source_hash()}")
    from benchmarks.bench_qr_asset_orthogonalize import load_qr_asset
    QR_MODULE = load_qr_asset()
    matrix = matrix_for()
    candidates = (
        (0, "normalize"),
        (1, "normalize"),
        (1, "newton"),
        (1, "complete_qr"),
    )
    screens = {}
    viable = []
    for candidate in candidates:
        output = parent(matrix, candidate)
        checker = check_implementation(matrix, output)
        key = f"call{candidate[0]}_{candidate[1]}"
        screens[key] = checker
        print(key, checker, flush=True)
        if checker[0]:
            viable.append(candidate)
    timings = {}
    for candidate in viable:
        key = f"call{candidate[0]}_{candidate[1]}"
        timings[key] = paired(matrix, candidate)
        print(key, timings[key], flush=True)
    result = {
        "experiment": "E666 dense1024 root CQR checkpoint ablation",
        "source_hash": EXPECTED_HASH,
        "call_semantics": {"0": "low after range3", "1": "low after range6", "2": "projected high final"},
        "screens": screens,
        "timings": timings,
        "source_hash_after": source_hash(),
    }
    (ROOT / "results/e666_dense1024_root_cqr_ablation.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
