"""E1517: exploit the null128/positive384 split in lowrank512's final Newton."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import statistics

import torch

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "7f66a70980ffe2e9b3f1a4206ef12332a6d4f4634e4e49acf803babd9608a400"
OUTPUT = ROOT / "results/e1517_mixed512_lowrank_block_newton.json"


def digest() -> str:
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


@torch.no_grad()
def capture_lowrank(data: torch.Tensor) -> torch.Tensor:
    original = sub._e212_mixed_lowrank512
    captured = []

    def wrapped(matrix):
        captured.append(matrix.detach().clone())
        return original(matrix)

    sub._e212_mixed_lowrank512 = wrapped
    try:
        sub.custom_kernel(data)
        torch.cuda.synchronize()
    finally:
        sub._e212_mixed_lowrank512 = original
    if len(captured) != 1:
        raise RuntimeError(len(captured))
    return captured[0]


def newton(vectors: torch.Tensor) -> torch.Tensor:
    gram = vectors.mT @ vectors
    gram.mul_(-0.5)
    gram.diagonal(dim1=-2, dim2=-1).add_(1.5)
    return vectors @ gram


def cross_correct(null: torch.Tensor, positive: torch.Tensor, passes: int = 1):
    for _ in range(passes):
        cross = null.mT @ positive
        old_null, old_positive = null, positive
        null = old_null - 0.5 * (old_positive @ cross.mT)
        positive = old_positive - 0.5 * (old_null @ cross)
    return null, positive


@torch.no_grad()
def candidate(data: torch.Tensor, mode: str):
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("high")
    try:
        batch, n, _ = data.shape
        trace_sum = sub._e212_mixed_lowrank_mean(0.01, 384) * 384.0
        upper = data.diagonal(dim1=-2, dim2=-1).sum(dim=-1) / trace_sum
        projector = sub._identity_minus_scaled(data, upper)
        for _ in range(8):
            projector = projector @ projector
        projector = 0.5 * (projector + projector.mT)
        null = sub._rankdef_cqr128(
            projector[:, :, :128].clone(), ridge=1.0e-6,
            gram_precision="highest",
        )
        null = sub.normalize_columns_(projector @ null)
        for checkpoint in range(3):
            null = projector @ null
            if checkpoint == 0:
                null = sub.normalize_columns_(null)
            else:
                null = sub._rankdef_cqr128(
                    null, ridge=1.0e-7, gram_precision="high"
                )
        positive = sub._rankdef_householder_complement(null)
        projected = positive.mT @ data @ positive
        rotation, positive_values = sub._e212_mixed_positive384_eigh(projected)
        positive_vectors = positive @ rotation
        if mode == "positive":
            positive_vectors = newton(positive_vectors)
            vectors = torch.cat((null, positive_vectors), dim=-1)
        elif mode == "blocks":
            vectors = torch.cat((newton(null), newton(positive_vectors)), dim=-1)
        elif mode == "none":
            vectors = torch.cat((null, positive_vectors), dim=-1)
        elif mode == "cross":
            null, positive_vectors = cross_correct(null, positive_vectors)
            vectors = torch.cat((null, positive_vectors), dim=-1)
        elif mode == "cross2":
            null, positive_vectors = cross_correct(null, positive_vectors, 2)
            vectors = torch.cat((null, positive_vectors), dim=-1)
        elif mode == "blocks_cross":
            null, positive_vectors = newton(null), newton(positive_vectors)
            null, positive_vectors = cross_correct(null, positive_vectors)
            vectors = torch.cat((null, positive_vectors), dim=-1)
        else:
            raise ValueError(mode)
        values = torch.cat((
            torch.zeros((batch, 128), device=data.device), positive_values
        ), dim=1)
        return sub._certify_eigh_output(
            data, vectors, values,
            windows=((1, 4, -8, 8), (7, 16, -4, 4), (5, 8, -8, 8),
                     (13, 16, -4, 4), (1, 1, -40, 0)),
            eigen_margin=0.90,
        )
    finally:
        torch.set_float32_matmul_precision(previous)


def paired(a, b, pairs=32):
    aa, bb, savings = [], [], []
    for _ in range(8):
        a(); b()
    torch.cuda.synchronize()
    for index in range(pairs):
        first, second = (a, b) if index % 2 == 0 else (b, a)
        e0 = torch.cuda.Event(enable_timing=True)
        e1 = torch.cuda.Event(enable_timing=True)
        e2 = torch.cuda.Event(enable_timing=True)
        e0.record(); first(); e1.record(); second(); e2.record(); e2.synchronize()
        x, y = float(e0.elapsed_time(e1)), float(e1.elapsed_time(e2))
        av, bv = (x, y) if index % 2 == 0 else (y, x)
        aa.append(av); bb.append(bv); savings.append(av - bv)
    return {
        "base_median_ms": statistics.median(aa),
        "candidate_median_ms": statistics.median(bb),
        "paired_saving_median_ms": statistics.median(savings),
        "wins": sum(x > 0 for x in savings),
        "pairs": pairs,
    }


@torch.no_grad()
def main():
    if digest() != EXPECTED:
        raise RuntimeError(digest())
    full = generate_input(640, 512, 2, benchmark_input_seed(770001), "mixed")
    lowrank = capture_lowrank(full)
    production = sub._e212_mixed_lowrank512(lowrank)
    rows = {}
    for mode in ("cross", "cross2", "blocks_cross"):
        exact_calls = []
        old_eigh = torch.linalg.eigh

        def tracked(matrix, *args, **kwargs):
            exact_calls.append(list(matrix.shape))
            return old_eigh(matrix, *args, **kwargs)

        torch.linalg.eigh = tracked
        try:
            output = candidate(lowrank, mode)
            torch.cuda.synchronize()
        finally:
            torch.linalg.eigh = old_eigh
        route_timing = paired(
            lambda: sub._e212_mixed_lowrank512(lowrank),
            lambda m=mode: candidate(lowrank, m),
        )
        old = sub._e212_mixed_lowrank512
        sub._e212_mixed_lowrank512 = lambda matrix, m=mode: candidate(matrix, m)
        try:
            parent_output = sub.custom_kernel(full)
            parent_check = list(check_implementation(full, parent_output))
            parent_timing = paired(
                lambda: (setattr(sub, "_e212_mixed_lowrank512", old),
                         sub.custom_kernel(full))[1],
                lambda m=mode: (setattr(
                    sub, "_e212_mixed_lowrank512",
                    lambda matrix: candidate(matrix, m)
                ), sub.custom_kernel(full))[1],
                pairs=20,
            )
        finally:
            sub._e212_mixed_lowrank512 = old
        rows[mode] = {
            "checker": list(check_implementation(lowrank, output)),
            "parent_checker": parent_check,
            "exact_calls": exact_calls,
            "route_timing": route_timing,
            "parent_timing": parent_timing,
            "q_max_abs_vs_production": float((output[0] - production[0]).abs().max()),
            "l_max_abs_vs_production": float((output[1] - production[1]).abs().max()),
        }
        print(mode, rows[mode], flush=True)
    result = {
        "experiment": "E1517 mixed512 lowrank block Newton",
        "submission_sha256": EXPECTED,
        "lowrank_shape": list(lowrank.shape),
        "variants": rows,
        "submission_sha256_at_finish": digest(),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
