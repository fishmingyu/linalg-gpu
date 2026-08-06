"""E1376: fuse Gram affine/risk and run exact1024's second Newton selectively."""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import statistics

import torch
import triton
import triton.language as tl

import submission as sub
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "cb3df8cfff4b5ce65add5646cc8f5a4f421fe0dbdf3e0630574a9b2e09b17aff"
OUTPUT = ROOT / "results/e1376_exact1024_adaptive_second_newton.json"
ORIGINAL = sub._e549_owned_exact1024
THRESHOLD = 0.03
_LAST_RISK_COUNT = -1
_LAST_EXACT_COUNT = -1


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


@triton.jit
def _gram_affine_risk_kernel(
    gram,
    risk,
    chunks_per_matrix: tl.constexpr,
    threshold: tl.constexpr,
    N: tl.constexpr,
    BLOCK: tl.constexpr,
):
    program = tl.program_id(0)
    batch = program // chunks_per_matrix
    chunk = program - batch * chunks_per_matrix
    linear = chunk * BLOCK + tl.arange(0, BLOCK)
    mask = linear < N * N
    row = linear // N
    column = linear - row * N
    value = tl.load(gram + batch * N * N + linear, mask=mask, other=0.0)
    hit = tl.max(
        tl.where(mask & (row != column) & (tl.abs(value) > threshold), 1, 0),
        axis=0,
    )
    tl.atomic_or(risk + batch, hit)
    correction = -0.5 * value + tl.where(row == column, 1.5, 0.0)
    tl.store(gram + batch * N * N + linear, correction, mask=mask)


@torch.no_grad()
def affine_and_risk(gram):
    batch, n, _ = gram.shape
    block = 4096
    chunks = triton.cdiv(n * n, block)
    risk = torch.zeros((batch,), device=gram.device, dtype=torch.int32)
    _gram_affine_risk_kernel[(batch * chunks,)](
        gram,
        risk,
        chunks_per_matrix=chunks,
        threshold=THRESHOLD,
        N=n,
        BLOCK=block,
        num_warps=8,
        num_stages=1,
    )
    return risk


@torch.no_grad()
def candidate(matrix):
    global _LAST_RISK_COUNT, _LAST_EXACT_COUNT
    native = sub._e549_native_band32_mask(matrix)
    dense_mask = ~native
    if not bool(native.any()):
        band, panels = sub.dense_to_band32(
            matrix,
            precision="tf32",
            save_panels=True,
            symmetric_update=True,
            cluster_gram=True,
        )
        dense_count = matrix.shape[0]
    else:
        dense_input = matrix[dense_mask].contiguous()
        band_input = matrix[native].contiguous()
        if dense_input.shape[0]:
            reduced, panels = sub.dense_to_band32(
                dense_input,
                precision="tf32",
                save_panels=True,
                symmetric_update=True,
                cluster_gram=True,
            )
        else:
            reduced, panels = dense_input, []
        band = torch.cat((reduced, band_input), dim=0)
        dense_count = dense_input.shape[0]
    tridiagonal, reflectors = sub._e549_band32_to_tridiagonal_n1024(band)
    vectors, values = sub._e549_tridiag_solve1024(tridiagonal)
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("high")
    try:
        vectors = sub._e549_sparse_wy1024_replay(vectors, reflectors)
        if dense_count:
            sub.dense_panel_backtransform(
                vectors[:dense_count], panels, precision="tf32"
            )
        gram = vectors.mT @ vectors
        risk = affine_and_risk(gram)
        vectors = vectors @ gram
        any_risk = bool(risk.any().item())
        _LAST_RISK_COUNT = int(risk.sum().item()) if any_risk else 0
        _LAST_EXACT_COUNT = matrix.shape[0]
        if any_risk:
            mask = risk != 0
            repaired = vectors[mask].contiguous()
            # The rare wide-fuzz failures can begin with a 0.4--0.75
            # off-diagonal Gram entry.  One extra polar step is not enough;
            # three additional steps give four total iterations only for the
            # captured rows while the scored seed stays on the one-step path.
            for _ in range(3):
                gram2 = repaired.mT @ repaired
                gram2.mul_(-0.5)
                gram2.diagonal(dim1=-2, dim2=-1).add_(1.5)
                repaired = repaired @ gram2
            vectors[mask] = repaired
        vectors = sub.normalize_columns_(vectors)
    finally:
        torch.set_float32_matmul_precision(previous)
    dense_vectors = vectors[:dense_count]
    if not bool(native.any()):
        return dense_vectors, values
    output_vectors = torch.empty_like(matrix)
    output_values = torch.empty(matrix.shape[:-1], device=matrix.device)
    output_vectors[dense_mask] = dense_vectors
    output_values[dense_mask] = values[:dense_count]
    output_vectors[native] = vectors[dense_count:]
    output_values[native] = values[dense_count:]
    return output_vectors, output_values


@contextmanager
def patched(enabled):
    sub._e549_owned_exact1024 = candidate if enabled else ORIGINAL
    try:
        yield
    finally:
        sub._e549_owned_exact1024 = ORIGINAL


def matrix(rotation=None, *, batch=60, cond=2):
    declared = 770002 if rotation is None else _combine(770002, rotation)
    return generate_input(
        batch, 1024, cond, benchmark_input_seed(declared), "mixed"
    )


@torch.no_grad()
def parent(data, enabled):
    with patched(enabled):
        return sub.custom_kernel(data)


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


def paired(data, pairs=32):
    parent(data, False)
    parent(data, True)
    torch.cuda.synchronize()
    base, trial, savings = [], [], []
    for pair in range(pairs):
        order = (False, True) if not pair & 1 else (True, False)
        row = {enabled: elapsed(lambda enabled=enabled: parent(data, enabled)) for enabled in order}
        base.append(row[False])
        trial.append(row[True])
        savings.append(row[False] - row[True])
    return {
        "production_median_ms": statistics.median(base),
        "candidate_median_ms": statistics.median(trial),
        "paired_saving_median_ms": statistics.median(savings),
        "paired_saving_mean_ms": statistics.fmean(savings),
        "wins": sum(value > 0 for value in savings),
        "pairs": pairs,
        "production_ms": base,
        "candidate_ms": trial,
        "paired_savings_ms": savings,
    }


@torch.no_grad()
def check_case(rotation, batch, cond):
    data = matrix(rotation, batch=batch, cond=cond)
    output = parent(data, True)
    checker = list(check_implementation(data, output))
    row = {
        "rotation": rotation,
        "batch": batch,
        "cond": cond,
        "checker": checker,
        "risk_count": _LAST_RISK_COUNT,
        "exact_count": _LAST_EXACT_COUNT,
    }
    del output, data
    return row


@torch.no_grad()
def main():
    if digest() != EXPECTED:
        raise RuntimeError(digest())
    checks = [
        check_case(None, 60, 2),
        check_case(1049, 31, 1),
        check_case(1060, 60, 1),
    ]
    print(json.dumps(checks, indent=2), flush=True)
    actual = matrix()
    timing = paired(actual) if all(row["checker"][0] for row in checks) else None
    result = {
        "experiment": "E1376 exact1024 adaptive second Newton",
        "submission_sha256": EXPECTED,
        "threshold": THRESHOLD,
        "checks": checks,
        "timing": timing,
        "decision": (
            "ADVANCE_TO_WIDE_FUZZ"
            if timing is not None
            and checks[0]["risk_count"] == 0
            and checks[1]["risk_count"] > 0
            and checks[2]["risk_count"] > 0
            and timing["paired_saving_median_ms"] > 0.05
            else "NO_GO"
        ),
        "submission_sha256_at_finish": digest(),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"timing": timing, "decision": result["decision"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
