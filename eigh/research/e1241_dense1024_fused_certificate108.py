"""E1241: fused reduction for dense1024's fixed 108-column certificate.

The selected columns, FP32 products/Gram, thresholds, ordering test, and exact
fallback are unchanged.  Only residual/orthogonality/order tensor reductions
are folded into the existing E668 partial layout plus a 108-aware final CTA.
"""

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
EXPECTED = "67d8983b5273339571b6656451f2dfcae699b94c342884589e7f2922a1582bd7"
OUTPUT = ROOT / "results/e1241_dense1024_fused_certificate108.json"
ORIGINAL = sub._certify_eigh_output
WINDOWS = (
    (1, 4, -16, 17),
    (1, 2, -16, 17),
    (3, 4, -16, 17),
    (7, 8, -4, 5),
)
ROTATIONS = (17, 5907, 99173, 20260703, 3, 42, 123, 1729)


@triton.jit
def final108_kernel(
    workspace,
    values,
    matrix_scale_input,
    safe,
    scores,
    matrix_scale_stride: tl.constexpr,
    selected_count: tl.constexpr,
    eigen_limit: tl.constexpr,
    ordering_limit: tl.constexpr,
    n: tl.constexpr,
):
    batch = tl.program_id(0)
    columns = tl.arange(0, n)
    selected = tl.arange(0, 128)
    selected_mask = selected < selected_count
    base = batch * 4 * n
    matrix_scale = tl.maximum(
        tl.load(matrix_scale_input + batch * matrix_scale_stride), 1.0e-30
    )
    eigen_residual = tl.max(
        tl.load(
            workspace + base + n + selected,
            mask=selected_mask,
            other=0.0,
        ),
        axis=0,
    )
    orthogonality_score = tl.max(
        tl.load(
            workspace + base + 2 * n + selected,
            mask=selected_mask,
            other=0.0,
        ),
        axis=0,
    )
    local_values = tl.load(values + batch * n + columns)
    right = tl.load(
        values + batch * n + columns + 1,
        mask=(columns + 1) < n,
        other=float("inf"),
    )
    ordering_error = tl.max(local_values - right, axis=0)
    value_scale = tl.maximum(tl.max(tl.abs(local_values), axis=0), 1.0)
    eigen_score = eigen_residual / matrix_scale
    ordering_score = ordering_error / value_scale
    decision = (
        (eigen_score <= eigen_limit)
        & (orthogonality_score <= 0.002)
        & (ordering_score <= ordering_limit)
        & (eigen_score == eigen_score)
        & (orthogonality_score == orthogonality_score)
        & (ordering_score == ordering_score)
        & (tl.abs(eigen_score) < float("inf"))
        & (tl.abs(orthogonality_score) < float("inf"))
        & (tl.abs(ordering_score) < float("inf"))
    )
    tl.store(safe + batch, decision)
    tl.store(scores + batch * 4, eigen_score)
    tl.store(scores + batch * 4 + 1, orthogonality_score)
    tl.store(scores + batch * 4 + 2, ordering_score)
    tl.store(scores + batch * 4 + 3, matrix_scale)


@torch.no_grad()
def fused_dense_certificate(data, vectors, values, matrix_scale):
    batch, n, _ = data.shape
    chunks = []
    for numerator, denominator, left, right in WINDOWS:
        center = numerator * n // denominator
        chunks.append(
            torch.arange(
                max(0, center + left),
                min(n, center + right),
                device=data.device,
            )
        )
    indices = torch.cat(chunks)
    selected_vectors = vectors.index_select(2, indices)
    selected_values = values.index_select(1, indices)
    selected_count = selected_vectors.shape[-1]
    if selected_count != 108:
        raise RuntimeError(f"expected 108 selected columns, got {selected_count}")
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    try:
        products = data @ selected_vectors
        gram = selected_vectors.mT @ selected_vectors
        workspace = torch.empty((batch, 4, n), device=data.device)
        safe = torch.empty((batch,), device=data.device, dtype=torch.bool)
        scores = torch.empty((batch, 4), device=data.device)
        sub._e668_certificate_partial_reduction_kernel[
            (batch, triton.cdiv(selected_count, 8))
        ](
            data,
            selected_vectors,
            selected_values,
            products,
            gram,
            values,
            workspace,
            selected_count=selected_count,
            n=n,
            block_cols=8,
            supplied_scale=True,
            num_warps=8,
            num_stages=1,
        )
        eps = torch.finfo(torch.float32).eps
        final108_kernel[(batch,)](
            workspace,
            values,
            matrix_scale,
            safe,
            scores,
            matrix_scale_stride=matrix_scale.stride(0),
            selected_count=selected_count,
            eigen_limit=0.975 * 200.0 * float(n) * eps,
            ordering_limit=0.975 * 100.0 * float(n) * eps,
            n=n,
            num_warps=8,
            num_stages=1,
        )
    finally:
        torch.set_float32_matmul_precision(previous)
    if bool(safe.all().item()):
        return vectors, values
    repair = ~safe
    exact_values, exact_vectors = torch.linalg.eigh(data[repair].contiguous())
    vectors = vectors.clone()
    values = values.clone()
    vectors[repair] = exact_vectors
    values[repair] = exact_values
    return vectors, values


def candidate_certificate(
    data,
    vectors,
    values,
    windows=(),
    *,
    adaptive_gap_count=0,
    eigen_margin=0.975,
    residual_probe_count=0,
    residual_probe_threshold=0.0,
    matrix_scale=None,
):
    if (
        data.shape[-1] == 1024
        and windows == WINDOWS
        and adaptive_gap_count == 0
        and eigen_margin == 0.975
        and residual_probe_count == 0
        and residual_probe_threshold == 0.0
        and matrix_scale is not None
    ):
        return fused_dense_certificate(data, vectors, values, matrix_scale)
    return ORIGINAL(
        data,
        vectors,
        values,
        windows,
        adaptive_gap_count=adaptive_gap_count,
        eigen_margin=eigen_margin,
        residual_probe_count=residual_probe_count,
        residual_probe_threshold=residual_probe_threshold,
        matrix_scale=matrix_scale,
    )


@contextmanager
def patched(candidate):
    sub._certify_eigh_output = candidate_certificate if candidate else ORIGINAL
    try:
        yield
    finally:
        sub._certify_eigh_output = ORIGINAL


def matrix(rotation=None):
    declared = 75342 if rotation is None else _combine(75342, rotation)
    return generate_input(60, 1024, 2, benchmark_input_seed(declared), "dense")


@torch.no_grad()
def parent(data, candidate):
    with patched(candidate):
        return sub.custom_kernel(data)


def elapsed(function):
    clear_l2_cache()
    begin, end = torch.cuda.Event(True), torch.cuda.Event(True)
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
    samples = {"production": [], "candidate": []}
    savings = []
    for index in range(pairs):
        order = ((False, "production"), (True, "candidate"))
        if index & 1:
            order = tuple(reversed(order))
        local = {}
        for enabled, label in order:
            local[label] = elapsed(lambda enabled=enabled: parent(data, enabled))
            samples[label].append(local[label])
        savings.append(local["production"] - local["candidate"])
    return {
        "pairs": pairs,
        "production_median_ms": statistics.median(samples["production"]),
        "candidate_median_ms": statistics.median(samples["candidate"]),
        "median_paired_saving_ms": statistics.median(savings),
        "wins": sum(value > 0 for value in savings),
        "samples_ms": samples,
        "paired_savings_ms": savings,
    }


@torch.no_grad()
def main():
    digest = hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()
    if digest != EXPECTED:
        raise RuntimeError(digest)
    data = matrix()
    production = parent(data, False)
    candidate = parent(data, True)
    equivalence = {
        "q_max_abs": float((production[0] - candidate[0]).abs().amax()),
        "l_max_abs": float((production[1] - candidate[1]).abs().amax()),
    }
    checker = list(check_implementation(data, candidate))
    timing = paired(data)
    rotations = []
    decision = "NO_GO"
    if checker[0] and equivalence == {"q_max_abs": 0.0, "l_max_abs": 0.0} and timing["median_paired_saving_ms"] >= 0.08:
        decision = "ROTATIONS"
        for rotation in ROTATIONS:
            rotated = matrix(rotation)
            base = parent(rotated, False)
            output = parent(rotated, True)
            check = list(check_implementation(rotated, output))
            equal = bool(torch.equal(base[0], output[0]) and torch.equal(base[1], output[1]))
            rotations.append({"rotation": rotation, "checker": check, "bitwise": equal})
            if not check[0] or not equal:
                decision = "NO_GO_ROTATION"
                break
        else:
            decision = "PROMOTE"
    result = {
        "experiment": "E1241 dense1024 fused certificate108",
        "submission_sha256": EXPECTED,
        "equivalence": equivalence,
        "checker": checker,
        "timing": timing,
        "rotations": rotations,
        "decision": decision,
        "submission_sha256_at_finish": digest,
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
