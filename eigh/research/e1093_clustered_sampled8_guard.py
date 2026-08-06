"""E1093: probe an eight-row-stride clustered residual guard."""

from __future__ import annotations

from contextlib import contextmanager
import functools
import hashlib
import inspect
import json
from pathlib import Path
import statistics

import torch

import submission as sub
from reference import check_implementation
from research.e1080_clustered_active_qr_high import matrix
from research.e1090_clustered_fast_no_guard import CANDIDATE as NO_GUARD
from research.e1091_clustered_fused_guard import fused_guard as full_guard
from research.e1092_clustered_sampled_guard import SOURCE as SAMPLE4_SOURCE
from research.e1092_clustered_sampled_guard import NAME as SAMPLE4_NAME
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "8ea84fc359fde12b0402ad75d11f39bb50bc1eec4d0f9936e8bbf2870f3d79fe"
OUTPUT = ROOT / "results/e1093_clustered_sampled8_guard.json"
ORIGINAL = sub._clustered512_eigh_qr
NAME = "e1093_clustered_sampled8_boundary2_guard"
SOURCE = (
    SAMPLE4_SOURCE
    .replace(SAMPLE4_NAME, NAME)
    .replace("constexpr int STRIDE = 4;", "constexpr int STRIDE = 8;")
    .replace(
        "0.78f * 200.0f * N * 1.1920928955078125e-7f",
        "0.70f * 200.0f * N * 1.1920928955078125e-7f",
    )
)


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


@functools.cache
def kernel():
    return sub.CUDAKernel(sub._fast_nvrtc_compile(SOURCE, NAME), NAME)


@torch.no_grad()
def sampled_guard(data, vectors, values, *, return_state=False):
    batch = data.shape[0]
    risk = torch.empty((batch,), device=data.device, dtype=torch.bool)
    scores = torch.empty((batch,), device=data.device)
    any_risk = torch.zeros((1,), device=data.device, dtype=torch.int32)
    kernel().launch(
        (batch, 1, 1), (512, 1, 1),
        (data, vectors, values, risk, any_risk, scores, batch),
    )
    bad = bool(any_risk.item())
    indices = torch.nonzero(risk, as_tuple=False).flatten() if bad else None
    if return_state:
        return indices, risk, scores
    return indices


def build():
    source = inspect.getsource(ORIGINAL).replace(
        "def _clustered512_eigh_qr (", "def e1093_clustered (", 1
    )
    begin = source.index("    boundary_vectors =")
    end = source.index("    torch .set_float32_matmul_precision (previous )", begin)
    guard = source[begin:end]
    exact_begin = guard.index("    if indices .numel ():")
    exact = guard[exact_begin:].replace(
        "    if indices .numel ():", "    if indices is not None:", 1
    )
    replacement = "    indices =sampled_guard (data ,vectors ,values )\n" + exact
    namespace = dict(sub.__dict__)
    namespace["sampled_guard"] = sampled_guard
    exec(compile(source[:begin] + replacement + source[end:], __file__, "exec"), namespace)
    return namespace["e1093_clustered"]


CANDIDATE = build()


@contextmanager
def patched(enabled):
    sub._clustered512_eigh_qr = CANDIDATE if enabled else ORIGINAL
    try:
        yield
    finally:
        sub._clustered512_eigh_qr = ORIGINAL


@torch.no_grad()
def parent(data, enabled):
    with patched(enabled):
        return sub.custom_kernel(data)


def elapsed(function):
    clear_l2_cache(); begin, end = torch.cuda.Event(True), torch.cuda.Event(True)
    begin.record(); output = function(); end.record(); end.synchronize()
    value = float(begin.elapsed_time(end)); del output
    return value


def paired(data, pairs=24):
    for enabled in (False, True, True, False):
        output = parent(data, enabled); del output
    torch.cuda.synchronize()
    base, trial, savings = [], [], []
    for index in range(pairs):
        order = (False, True) if not index & 1 else (True, False)
        row = {enabled: elapsed(lambda enabled=enabled: parent(data, enabled)) for enabled in order}
        base.append(row[False]); trial.append(row[True]); savings.append(row[False] - row[True])
    return {
        "base_median_ms": statistics.median(base),
        "candidate_median_ms": statistics.median(trial),
        "paired_saving_median_ms": statistics.median(savings),
        "wins": sum(value > 0 for value in savings),
        "pairs": pairs,
    }


@torch.no_grad()
def audit(data):
    vectors, values = NO_GUARD(data, fast_active=True)
    full_indices, full_risk, full_scores = full_guard(data, vectors, values, return_state=True)
    sample_indices, sample_risk, sample_scores = sampled_guard(data, vectors, values, return_state=True)
    missed = full_risk & ~sample_risk
    extra = sample_risk & ~full_risk
    return {
        "full_count": int(full_risk.sum().item()),
        "sampled_count": int(sample_risk.sum().item()),
        "missed_count": int(missed.sum().item()),
        "extra_count": int(extra.sum().item()),
        "full_score_max": float(full_scores.max().item()),
        "sampled_score_max": float(sample_scores.max().item()),
        "full_indices": [] if full_indices is None else full_indices.cpu().tolist(),
        "sampled_indices": [] if sample_indices is None else sample_indices.cpu().tolist(),
    }


@torch.no_grad()
def main():
    if digest() != EXPECTED:
        raise RuntimeError(digest())
    data = matrix()
    guard_audit = audit(data)
    output = parent(data, True)
    checker = list(check_implementation(data, output)); del output
    timing = paired(data) if checker[0] and guard_audit["missed_count"] == 0 else None
    result = {
        "experiment": "E1093 clustered sampled8 boundary guard",
        "submission_sha256": EXPECTED,
        "guard_audit": guard_audit,
        "checker": checker,
        "timing": timing,
        "submission_sha256_at_finish": digest(),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
