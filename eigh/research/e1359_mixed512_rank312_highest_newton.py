"""E1359: recover rank312 mixed512 robustness with an FP32 final Newton step."""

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
from reference import check_implementation
from research import e1053_mixed512_rank312_pdl as pdl
from research import e995c_mixed512_adaptive_rank312 as route
from utils import clear_l2_cache


EXPECTED = "cb3df8cfff4b5ce65add5646cc8f5a4f421fe0dbdf3e0630574a9b2e09b17aff"
OUTPUT = ROOT / "results/e1359_mixed512_rank312_highest_newton.json"
ORIGINAL = sub.mixed_dense_fast
RANK = 312
ROTATIONS = (3, 17, 42, 123, 1729, 5907, 99173, 271828, 314159, 8675309, 20260703)


@torch.no_grad()
def candidate(data, *, hybrid_solver=None):
    batch, n, _ = data.shape
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("high")
    try:
        basis = sub.normalize_columns_(data @ data[:, :, :RANK])
        padded = torch.empty((batch, n, 320), device=data.device)
        padded[:, :, :RANK] = basis
        padded[:, :, RANK:] = torch.eye(n, device=data.device)[:, RANK:320]
        complete = sub.mixed_qr_active(padded.contiguous(), complete=True, module=None)
        top = complete[:, :, :RANK]
        tail = complete[:, :, RANK:]
        projected = top.mT @ data @ top
        rotation, top_values = pdl.owned(projected)
        top = top @ rotation
        vectors, values = route.merge(top, tail, top_values)
        torch.set_float32_matmul_precision("highest")
        gram = vectors.mT @ vectors
        gram.mul_(-0.5)
        gram.diagonal(dim1=-2, dim2=-1).add_(1.5)
        vectors = vectors @ gram
        return vectors, values
    finally:
        torch.set_float32_matmul_precision(previous)


@contextlib.contextmanager
def patched(enabled):
    sub.mixed_dense_fast = candidate if enabled else ORIGINAL
    try:
        yield
    finally:
        sub.mixed_dense_fast = ORIGINAL


@torch.no_grad()
def call(data, enabled):
    with patched(enabled):
        return sub.custom_kernel(data)


def event_ms(function):
    clear_l2_cache()
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    begin.record()
    output = function()
    end.record()
    end.synchronize()
    milliseconds = float(begin.elapsed_time(end))
    del output
    return milliseconds


def paired(production, candidate_fn, pairs):
    production()
    candidate_fn()
    torch.cuda.synchronize()
    samples = {"production": [], "candidate": []}
    savings = []
    for pair in range(pairs):
        order = ("production", "candidate") if pair % 2 == 0 else ("candidate", "production")
        row = {}
        for label in order:
            row[label] = event_ms(production if label == "production" else candidate_fn)
            samples[label].append(row[label])
        savings.append(row["production"] - row["candidate"])
    return {
        "production_median_ms": statistics.median(samples["production"]),
        "candidate_median_ms": statistics.median(samples["candidate"]),
        "paired_saving_median_ms": statistics.median(savings),
        "wins": sum(value > 0 for value in savings),
        "pairs": pairs,
        "production_ms": samples["production"],
        "candidate_ms": samples["candidate"],
        "paired_savings_ms": savings,
    }


@torch.no_grad()
def main():
    digest = hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()
    if digest != EXPECTED:
        raise RuntimeError(f"source drift: {digest}")
    checks = []
    for rotation in (None, *ROTATIONS):
        data = route.mixed(rotation)
        output = call(data, True)
        torch.cuda.synchronize()
        check = list(check_implementation(data, output))
        checks.append({
            "rotation": rotation,
            "checker": check,
            "finite": bool(torch.isfinite(output[0]).all() and torch.isfinite(output[1]).all()),
        })
        print(rotation, checks[-1], flush=True)
        if not check[0]:
            break
    stage_timing = None
    parent_timing = None
    if all(row["checker"][0] and row["finite"] for row in checks):
        actual = route.mixed()
        unified = route.capture_unified(actual)
        stage_timing = paired(lambda: ORIGINAL(unified), lambda: candidate(unified), 24)
        parent_timing = paired(lambda: call(actual, False), lambda: call(actual, True), 32)
    result = {
        "experiment": "E1359 mixed512 rank312 plus highest-precision final Newton",
        "submission_sha256": digest,
        "checks": checks,
        "stage_timing": stage_timing,
        "parent_timing": parent_timing,
        "decision": (
            "ADVANCE"
            if parent_timing is not None
            and parent_timing["paired_saving_median_ms"] >= 0.15
            and parent_timing["wins"] >= 24
            else "NO_GO"
        ),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
