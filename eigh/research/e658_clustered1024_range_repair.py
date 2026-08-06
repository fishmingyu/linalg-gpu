"""Repair rare clustered1024 range misses with minimal extra purification."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import statistics

import torch

import submission as sub
from reference import check_implementation
from research import e655_e549_tf32_panel_polish as inputs
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
EXPECTED_HASH = "f00baf90c513f060726f1beccf3ff978bf0deda1938eedc49cc0c03dc018eba9"


def source_hash():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def clustered_group(data):
    _, repeated, _, stats = sub._e094_fused_n1024_route(data)
    dynamic = stats[:, 3] / stats[:, 2].clamp_min(1.0e-30)
    ratio = stats[:, 0] / stats[:, 1].clamp_min(1.0e-30).sqrt()
    clustered = (dynamic < 1.01) & (ratio > 1.0) & ~repeated
    return data[clustered].contiguous()


@torch.no_grad()
def candidate(matrix, extra_power=0, extra_cqr=False):
    batch, n, _ = matrix.shape
    negative_rank = n // 3
    padded_rank = 384
    identity = torch.eye(n, device=matrix.device).expand(batch, -1, -1)
    projector = 0.5 * (identity - matrix)
    leverage = projector.diagonal(dim1=-2, dim2=-1)
    indices = leverage.topk(negative_rank, dim=-1).indices
    low = projector.gather(
        2, indices[:, None, :].expand(-1, n, -1)
    ).contiguous()
    low = projector @ low
    for _ in range(extra_power):
        low = projector @ low
    low = sub.cholesky_orthonormalize(
        low,
        passes=1,
        ridge=1.0e-5,
        final_ridge=1.0e-7,
        inverse_precision="highest",
        gram_precision="highest",
    )
    if extra_cqr:
        low = projector @ low
        if extra_cqr in ("normalize", "normalize2", "normalize3"):
            low = sub.normalize_columns_(low)
            repeats = (
                1 if extra_cqr == "normalize2"
                else 2 if extra_cqr == "normalize3"
                else 0
            )
            for _ in range(repeats):
                low = sub.normalize_columns_(projector @ low)
        elif extra_cqr in ("polar1_high", "polar2_high"):
            steps = 1 if extra_cqr == "polar1_high" else 2
            previous = torch.get_float32_matmul_precision()
            torch.set_float32_matmul_precision("high")
            for _ in range(steps):
                gram = low.mT @ low
                gram.mul_(-0.5)
                gram.diagonal(dim1=-2, dim2=-1).add_(1.5)
                low = low @ gram
            torch.set_float32_matmul_precision(previous)
        elif extra_cqr == "polar1_highest":
            previous = torch.get_float32_matmul_precision()
            torch.set_float32_matmul_precision("highest")
            gram = low.mT @ low
            gram.mul_(-0.5)
            gram.diagonal(dim1=-2, dim2=-1).add_(1.5)
            low = low @ gram
            torch.set_float32_matmul_precision(previous)
        else:
            low = sub.cholesky_orthonormalize(
                low,
                passes=1,
                ridge=1.0e-6,
                final_ridge=1.0e-8,
                inverse_precision="highest",
                gram_precision="highest",
            )
    seed = torch.empty((batch, n, padded_rank), device=matrix.device)
    seed[:, :, :negative_rank] = low
    seed[:, :, negative_rank:] = identity[:, :, negative_rank:padded_rank]
    vectors = sub.compact_wy_orthogonalize_1024x384(
        None,
        seed,
        complete=True,
        newton_steps=1,
        newton_precision="highest",
        paired_replay=True,
    )
    values = (vectors * (matrix @ vectors)).sum(1)
    values, order = values.sort(1)
    vectors = vectors.gather(2, order[:, None, :].expand(-1, n, -1))
    return vectors, values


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


def timed(function, repeats=16):
    for _ in range(2):
        function()
    torch.cuda.synchronize()
    samples = [elapsed(function) for _ in range(repeats)]
    return {"median_ms": statistics.median(samples), "samples_ms": samples}


@torch.no_grad()
def main():
    if source_hash() != EXPECTED_HASH:
        raise RuntimeError(f"source drift: {source_hash()}")
    datasets = {
        "actual": clustered_group(inputs.matrix_for()),
        "seed65535": clustered_group(inputs.matrix_for(65535)),
        "seed65536": clustered_group(inputs.matrix_for(65536)),
    }
    configs = {
        "production": None,
        "power1": (1, False),
        "power2": (2, False),
        "power1_normalize": (1, "normalize"),
        "power1_normalize2": (1, "normalize2"),
        "power1_normalize3": (1, "normalize3"),
        "power1_polar1_high": (1, "polar1_high"),
        "power1_polar2_high": (1, "polar2_high"),
        "power1_polar1_highest": (1, "polar1_highest"),
        "power1_cqr": (1, True),
    }
    rows = {}
    for name, config in configs.items():
        checks = {}
        for dataset, matrix in datasets.items():
            output = (
                sub._e549_clustered1024(matrix)
                if config is None
                else candidate(matrix, *config)
            )
            checks[dataset] = check_implementation(matrix, output)
        timing = timed(
            lambda config=config: (
                sub._e549_clustered1024(datasets["actual"])
                if config is None
                else candidate(datasets["actual"], *config)
            )
        )
        rows[name] = {"checks": checks, "timing": timing}
        print(name, rows[name], flush=True)
    passing = [
        name
        for name, row in rows.items()
        if name != "production"
        and all(check[0] for check in row["checks"].values())
    ]
    best = min(
        passing,
        key=lambda name: rows[name]["timing"]["median_ms"],
        default=None,
    )
    result = {
        "experiment": "E658 clustered1024 range repair",
        "source_hash": EXPECTED_HASH,
        "counts": {name: matrix.shape[0] for name, matrix in datasets.items()},
        "rows": rows,
        "best": best,
        "source_hash_after": source_hash(),
    }
    (ROOT / "results/e658_clustered1024_range_repair.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )
    print(json.dumps({"best": best}, indent=2), flush=True)


if __name__ == "__main__":
    main()
