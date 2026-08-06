"""Revisit rowscale7 peeling now that mixed1024 uses the owned B32 core."""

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
EXPECTED_HASH = "abf45789e98c31ae52e17cdaeb516df02141adfb696eaede58cd35660bf98f4b"
ORIGINAL = sub._mixed_1024_repeated_partitioned


def source_hash():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def matrix_for(global_seed=None):
    declared = 770002
    if global_seed is not None:
        declared = _combine(declared, global_seed)
    return generate_input(60, 1024, 2, benchmark_input_seed(declared), "mixed")


@torch.no_grad()
def rowscale1024(matrix):
    batch, n, _ = matrix.shape
    rank = n // 2
    local_q, local_l = sub._e083_dense512(
        matrix[:, :rank, :rank].contiguous()
    )
    vectors = torch.eye(n, device=matrix.device).expand(batch, -1, -1).clone()
    vectors[:, :rank, :rank] = local_q
    values = torch.cat(
        (local_l, torch.zeros((batch, n - rank), device=matrix.device)),
        dim=-1,
    )
    values, order = values.sort(dim=-1)
    vectors = vectors.gather(2, order[:, None, :].expand(-1, n, -1))
    return vectors, values


@torch.no_grad()
def candidate(data, repeated, stats):
    trace = stats[:, 0]
    frobenius_squared = stats[:, 1].clamp_min(1.0e-30)
    dynamic = stats[:, 3] / stats[:, 2].clamp_min(1.0e-30)
    ratio = trace / frobenius_squared.sqrt()
    dense = (dynamic > 1.0e3) & (dynamic < 1.0e6) & (ratio.abs() < 0.5)
    clustered = (dynamic < 1.01) & (ratio > 1.0) & ~repeated
    rowscale = dynamic >= 1.0e6
    repeated = repeated & ~(dense | clustered | rowscale)
    exact = ~(dense | repeated | clustered | rowscale)

    vectors = torch.empty_like(data)
    values = torch.empty(data.shape[:-1], device=data.device, dtype=data.dtype)
    if bool(dense.any()):
        local = data[dense].contiguous()
        try:
            q, l = sub._dense_1024_specialized(local, low_precision_sign=True)
        except torch.linalg.LinAlgError:
            l, q = torch.linalg.eigh(local)
        vectors[dense], values[dense] = q, l
    if bool(repeated.any()):
        local = data[repeated].contiguous()
        previous = torch.get_float32_matmul_precision()
        try:
            q, l = sub.mixed_repeated_krylov_eigh(local, seed_width=112)
            torch.set_float32_matmul_precision("highest")
            identity = torch.eye(1024, device=data.device).expand(local.shape[0], -1, -1)
            q = 0.5 * q @ (3.0 * identity - q.mT @ q)
            torch.set_float32_matmul_precision(previous)
        except torch.linalg.LinAlgError:
            torch.set_float32_matmul_precision(previous)
            l, q = torch.linalg.eigh(local)
        vectors[repeated], values[repeated] = q, l
    if bool(clustered.any()):
        local = data[clustered].contiguous()
        q, l = sub._e549_clustered1024(local)
        vectors[clustered], values[clustered] = q, l
    if bool(rowscale.any()):
        local = data[rowscale].contiguous()
        q, l = rowscale1024(local)
        vectors[rowscale], values[rowscale] = q, l
    if bool(exact.any()):
        local = data[exact].contiguous()
        q, l = sub._e549_owned_exact1024(local)
        vectors[exact], values[exact] = q, l
    return vectors, values


@contextlib.contextmanager
def variant(use_candidate):
    sub._mixed_1024_repeated_partitioned = candidate if use_candidate else ORIGINAL
    try:
        yield
    finally:
        sub._mixed_1024_repeated_partitioned = ORIGINAL


@torch.no_grad()
def parent(matrix, use_candidate):
    with variant(use_candidate):
        return sub.custom_kernel(matrix)


def elapsed(function):
    clear_l2_cache()
    begin = torch.cuda.Event(enable_timing=True); end = torch.cuda.Event(enable_timing=True)
    begin.record(); output = function(); end.record(); end.synchronize()
    value = float(begin.elapsed_time(end)); del output
    return value


def paired(matrix, pairs=32):
    old = lambda: parent(matrix, False); new = lambda: parent(matrix, True)
    old(); new(); new(); old(); torch.cuda.synchronize()
    production, trial, savings = [], [], []
    for index in range(pairs):
        order = (("old", old), ("new", new)) if index % 2 == 0 else (("new", new), ("old", old))
        row = {}
        for name, function in order:
            row[name] = elapsed(function)
        production.append(row["old"]); trial.append(row["new"])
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
    if source_hash() != EXPECTED_HASH:
        raise RuntimeError(f"source drift: {source_hash()}")
    matrix = matrix_for()
    output = parent(matrix, True)
    checker = check_implementation(matrix, output)
    print("actual", checker, flush=True)
    timing = paired(matrix) if checker[0] else None
    print(timing, flush=True)
    result = {
        "experiment": "E672 mixed1024 rowscale7 peel from owned exact31",
        "source_hash": EXPECTED_HASH,
        "actual": checker,
        "parent32": timing,
        "source_hash_after": source_hash(),
    }
    (ROOT / "results/e672_mixed1024_rowscale_peel.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
