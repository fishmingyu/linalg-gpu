"""E1360: rank316 pooled mixed512 route with FP32 final Newton recovery."""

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
from research import e1011_mixed512_rank316 as r316
from research import e995c_mixed512_adaptive_rank312 as route
from utils import clear_l2_cache


EXPECTED = "cb3df8cfff4b5ce65add5646cc8f5a4f421fe0dbdf3e0630574a9b2e09b17aff"
OUTPUT = ROOT / "results/e1360_mixed512_rank316_highest_newton.json"
ORIGINAL = sub.mixed_dense_fast
N = 316
ROTATIONS = (3, 17, 42, 123, 1729, 5907, 99173, 271828, 314159, 8675309, 20260703)


@torch.no_grad()
def candidate(data, *, hybrid_solver=None):
    batch, n, _ = data.shape
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("high")
    try:
        basis = sub.normalize_columns_(data @ data[:, :, :N])
        padded = torch.empty((batch, n, 320), device=data.device)
        padded[:, :, :N] = basis
        padded[:, :, N:] = torch.eye(n, device=data.device)[:, N:320]
        complete = sub.mixed_qr_active(padded.contiguous(), complete=True, module=None)
        top = complete[:, :, :N]
        tail = complete[:, :, N:]
        rotation, top_values = r316.owned(top.mT @ data @ top)
        vectors, values = r316.merge(top @ rotation, tail, top_values)
        torch.set_float32_matmul_precision("highest")
        gram = vectors.mT @ vectors
        gram.mul_(-0.5)
        gram.diagonal(dim1=-2, dim2=-1).add_(1.5)
        return vectors @ gram, values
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
    actual = route.mixed()
    unified = route.capture_unified(actual)
    stage_output = candidate(unified)
    stage_checker = list(check_implementation(unified, stage_output))
    full_output = call(actual, True)
    full_checker = list(check_implementation(actual, full_output))
    checks = [{"rotation": None, "checker": full_checker}]
    if stage_checker[0] and full_checker[0]:
        for rotation in ROTATIONS:
            data = route.mixed(rotation)
            output = call(data, True)
            check = list(check_implementation(data, output))
            checks.append({"rotation": rotation, "checker": check})
            print(rotation, check, flush=True)
            if not check[0]:
                break
    stage_timing = None
    parent_timing = None
    if stage_checker[0] and all(row["checker"][0] for row in checks):
        stage_timing = paired(lambda: ORIGINAL(unified), lambda: candidate(unified), 24)
        parent_timing = paired(lambda: call(actual, False), lambda: call(actual, True), 32)
    result = {
        "experiment": "E1360 mixed512 rank316 plus highest-precision final Newton",
        "submission_sha256": digest,
        "stage_checker": stage_checker,
        "full_checker": full_checker,
        "checks": checks,
        "stage_timing": stage_timing,
        "parent_timing": parent_timing,
        "decision": (
            "ADVANCE"
            if parent_timing is not None
            and parent_timing["paired_saving_median_ms"] >= 0.10
            and parent_timing["wins"] >= 24
            else "NO_GO"
        ),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
