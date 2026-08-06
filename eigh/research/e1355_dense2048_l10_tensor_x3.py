"""E1355: replace dense2048 child-CQR L10 SIMT solves with tensor TF32x3."""

from __future__ import annotations

import contextlib
import functools
import hashlib
import json
from pathlib import Path
import statistics
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.e565_nearrank_trsm256_tf32x3 import NAME, SOURCE
from utils import clear_l2_cache


EXPECTED = "cb3df8cfff4b5ce65add5646cc8f5a4f421fe0dbdf3e0630574a9b2e09b17aff"
OUTPUT = ROOT / "results/e1355_dense2048_l10_tensor_x3.json"
ORIGINAL = sub._e084_trsm256_simt_strided
SHARED = (256 * 32 + 4 * 6 * 256) * 4


@functools.cache
def kernel():
    return sub.CUDAKernel(sub._fast_nvrtc_compile(SOURCE, NAME), NAME)


@torch.no_grad()
def tensor_x3(
    matrix,
    lower,
    *,
    source_rows,
    source_columns,
    row_offset,
    column_offset,
    rows,
):
    output = torch.empty(
        (matrix.shape[0], rows, 256), device=matrix.device, dtype=matrix.dtype
    )
    kernel().launch(
        (matrix.shape[0], (rows + 31) // 32, 1),
        (128, 1, 1),
        (
            matrix,
            lower,
            output,
            matrix.shape[0],
            source_rows,
            source_columns,
            row_offset,
            column_offset,
            rows,
            256,
            0,
        ),
        shared_mem=SHARED,
    )
    return output


@contextlib.contextmanager
def patched(candidate):
    sub._e084_trsm256_simt_strided = tensor_x3 if candidate else ORIGINAL
    try:
        yield
    finally:
        sub._e084_trsm256_simt_strided = ORIGINAL


@torch.no_grad()
def call(data, candidate, audit=False):
    original_eigh = torch.linalg.eigh
    exact = []

    def traced(matrix, *args, **kwargs):
        if matrix.ndim == 3 and matrix.shape[-2:] == (2048, 2048):
            exact.append(list(matrix.shape))
        return original_eigh(matrix, *args, **kwargs)

    if audit:
        torch.linalg.eigh = traced
    try:
        if candidate:
            with patched(True):
                output = sub.custom_kernel(data)
        else:
            output = sub.custom_kernel(data)
    finally:
        torch.linalg.eigh = original_eigh
    return output, exact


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


def paired(production, candidate, pairs):
    production()
    candidate()
    torch.cuda.synchronize()
    samples = {"production_ms": [], "candidate_ms": []}
    savings = []
    for pair in range(pairs):
        order = ("production", "candidate") if pair % 2 == 0 else ("candidate", "production")
        local = {}
        for label in order:
            value = event_ms(production if label == "production" else candidate)
            samples[f"{label}_ms"].append(value)
            local[label] = value
        savings.append(local["production"] - local["candidate"])
    return {
        **samples,
        "production_median_ms": statistics.median(samples["production_ms"]),
        "candidate_median_ms": statistics.median(samples["candidate_ms"]),
        "paired_saving_median_ms": statistics.median(savings),
        "wins": sum(value > 0 for value in savings),
        "pairs": pairs,
        "paired_savings_ms": savings,
    }


@torch.no_grad()
def main():
    digest = hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()
    if digest != EXPECTED:
        raise RuntimeError(f"source drift: {digest}")
    data = generate_input(8, 2048, 1, benchmark_input_seed(224466), "dense")
    captures = []

    def capture(matrix, lower, **kwargs):
        captures.append((matrix.detach().clone(), lower.detach().clone(), dict(kwargs)))
        return ORIGINAL(matrix, lower, **kwargs)

    sub._e084_trsm256_simt_strided = capture
    try:
        production_output, production_exact = call(data, False, audit=True)
    finally:
        sub._e084_trsm256_simt_strided = ORIGINAL
    candidate_output, candidate_exact = call(data, True, audit=True)
    torch.cuda.synchronize()
    stages = []
    for matrix, lower, kwargs in captures:
        reference = ORIGINAL(matrix, lower, **kwargs)
        candidate = tensor_x3(matrix, lower, **kwargs)
        torch.cuda.synchronize()
        difference = (candidate - reference).abs()
        stage_timing = paired(
            lambda m=matrix, l=lower, k=kwargs: ORIGINAL(m, l, **k),
            lambda m=matrix, l=lower, k=kwargs: tensor_x3(m, l, **k),
            20,
        )
        stages.append(
            {
                "shape": list(matrix.shape),
                "max_abs_delta": float(difference.amax()),
                "mean_abs_delta": float(difference.mean()),
                "finite": bool(torch.isfinite(candidate).all()),
                "timing": stage_timing,
            }
        )
    checker = list(check_implementation(data, candidate_output))
    equality = {
        "q": bool(torch.equal(production_output[0], candidate_output[0])),
        "l": bool(torch.equal(production_output[1], candidate_output[1])),
        "q_max_abs": float((production_output[0] - candidate_output[0]).abs().amax()),
        "l_max_abs": float((production_output[1] - candidate_output[1]).abs().amax()),
    }
    parent = None
    if checker[0] and production_exact == candidate_exact:
        parent = paired(
            lambda: call(data, False)[0],
            lambda: call(data, True)[0],
            24,
        )
    result = {
        "experiment": "E1355 dense2048 child-CQR L10 tensor TF32x3",
        "submission_sha256": digest,
        "production_checker": list(check_implementation(data, production_output)),
        "candidate_checker": checker,
        "production_exact": production_exact,
        "candidate_exact": candidate_exact,
        "equality": equality,
        "stages": stages,
        "parent": parent,
        "decision": (
            "PROMOTE"
            if parent is not None
            and parent["paired_saving_median_ms"] >= 0.15
            and parent["wins"] >= 18
            else "NO_GO"
        ),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
