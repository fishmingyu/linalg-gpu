"""Screen a shared fused certificate reduction for three scored routes.

This research-only harness preserves the selected A@Q and Gram GEMMs, all
windows/thresholds, the host safe synchronization, and exact fallback.  It
fuses only residual/Gram/order reductions when the caller already supplies a
matrix scale.  Production is never edited.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import sys
import time

import torch
import triton
import triton.language as tl


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import submission as sub
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


EXPECTED_HASH = os.environ.get(
    "EIGH_EXPECTED_HASH",
    "abf45789e98c31ae52e17cdaeb516df02141adfb696eaede58cd35660bf98f4b",
)
OUTPUT_PREFIX = os.environ.get("EIGH_OUTPUT_PREFIX", "e670")
ORIGINAL = sub._certify_eigh_output
ROTATIONS = (17, 5907, 99173, 20260703)
SPECS = {
    "dense1024": (60, 1024, 2, 75342, "dense"),
    "nearrank1024": (60, 1024, 0, 770005, "nearrank"),
    "lapack512": (
        640,
        512,
        0,
        780001,
        "lapack_dense_even_spectrum",
    ),
}


def source_hash() -> str:
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def require_hash(stage: str) -> None:
    actual = source_hash()
    if actual != EXPECTED_HASH:
        raise RuntimeError(
            f"source drift at {stage}: expected {EXPECTED_HASH}, got {actual}"
        )


@triton.jit
def _partial(
    selected_vectors,
    selected_values,
    products,
    gram,
    values,
    workspace,
    selected_count: tl.constexpr,
    n: tl.constexpr,
    block_cols: tl.constexpr,
):
    batch = tl.program_id(0)
    tile = tl.program_id(1)
    columns = tile * block_cols + tl.arange(0, block_cols)
    column_mask = columns < n
    selected_mask = columns < selected_count
    rows = tl.arange(0, n)

    product = tl.load(
        products
        + batch * n * selected_count
        + rows[:, None] * selected_count
        + columns[None, :],
        mask=selected_mask[None, :],
        other=0.0,
    )
    vector = tl.load(
        selected_vectors
        + batch * n * selected_count
        + rows[:, None] * selected_count
        + columns[None, :],
        mask=selected_mask[None, :],
        other=0.0,
    )
    local_values = tl.load(
        selected_values + batch * selected_count + columns,
        mask=selected_mask,
        other=0.0,
    )
    residual_l1 = tl.sum(
        tl.abs(product - vector * local_values[None, :]), axis=0
    )

    gram_rows = tl.arange(0, 128)
    gram_values = tl.load(
        gram
        + batch * selected_count * selected_count
        + gram_rows[:, None] * selected_count
        + columns[None, :],
        mask=(gram_rows[:, None] < selected_count)
        & selected_mask[None, :],
        other=0.0,
    )
    gram_values -= tl.where(
        (gram_rows[:, None] == columns[None, :])
        & selected_mask[None, :],
        1.0,
        0.0,
    )
    orthogonality_l1 = tl.sum(tl.abs(gram_values), axis=0)

    left = tl.load(
        values + batch * n + columns,
        mask=column_mask,
        other=-float("inf"),
    )
    right = tl.load(
        values + batch * n + columns + 1,
        mask=(columns + 1) < n,
        other=float("inf"),
    )
    ordering_error = left - right

    base = batch * 3 * n + columns
    tl.store(workspace + base, residual_l1, mask=column_mask)
    tl.store(workspace + base + n, orthogonality_l1, mask=column_mask)
    tl.store(workspace + base + 2 * n, ordering_error, mask=column_mask)


@triton.jit
def _final(
    workspace,
    values,
    matrix_scale,
    safe,
    matrix_scale_stride,
    eigen_limit: tl.constexpr,
    ordering_limit: tl.constexpr,
    n: tl.constexpr,
):
    batch = tl.program_id(0)
    columns = tl.arange(0, n)
    base = batch * 3 * n + columns
    scale = tl.load(matrix_scale + batch * matrix_scale_stride)
    scale = tl.maximum(scale, 1.0e-30)
    eigen_residual = tl.max(tl.load(workspace + base), axis=0)
    orthogonality_score = tl.max(
        tl.load(workspace + base + n), axis=0
    )
    ordering_error = tl.max(tl.load(workspace + base + 2 * n), axis=0)
    value_scale = tl.max(
        tl.abs(tl.load(values + batch * n + columns)), axis=0
    )
    value_scale = tl.maximum(value_scale, 1.0)
    eigen_score = eigen_residual / scale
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


def supported(
    data,
    adaptive_gap_count,
    residual_probe_count,
    residual_probe_threshold,
    matrix_scale,
) -> bool:
    return bool(
        data.shape[-1] in (512, 1024)
        and adaptive_gap_count in (0, 8)
        and residual_probe_count == 0
        and residual_probe_threshold == 0.0
        and matrix_scale is not None
    )


def select_columns(data, vectors, values, windows, adaptive_gap_count):
    n = data.shape[-1]
    if adaptive_gap_count:
        gaps = (values[:, 1:] - values[:, :-1]).abs()
        relative_gap = torch.minimum(
            gaps[:, :-1], gaps[:, 1:]
        ) / values[:, 1:-1].abs().clamp_min(1.0e-30)
        positive_start = n // 4
        indices = relative_gap[:, positive_start - 1 :].topk(
            adaptive_gap_count, dim=1, largest=False
        ).indices + positive_start
        if windows:
            fixed_chunks = []
            for numerator, denominator, left, right in windows:
                center = numerator * n // denominator
                fixed_chunks.append(
                    torch.arange(
                        max(0, center + left),
                        min(n, center + right),
                        device=data.device,
                    )
                )
            fixed = torch.cat(fixed_chunks)[None].expand(data.shape[0], -1)
            indices = torch.cat((indices, fixed), dim=1)
        selected_vectors = vectors.gather(
            2, indices[:, None, :].expand(-1, n, -1)
        )
        selected_values = values.gather(1, indices)
    else:
        chunks = []
        for numerator, denominator, left, right in windows:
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
    return selected_vectors, selected_values


@torch.no_grad()
def fused_safe(
    data,
    vectors,
    values,
    windows,
    adaptive_gap_count,
    eigen_margin,
    matrix_scale,
):
    n = data.shape[-1]
    selected_vectors, selected_values = select_columns(
        data, vectors, values, windows, adaptive_gap_count
    )
    selected_count = selected_vectors.shape[-1]
    if selected_count > 128:
        raise RuntimeError(f"selected_count {selected_count} exceeds kernel")
    products = data @ selected_vectors
    gram = selected_vectors.mT @ selected_vectors
    workspace = torch.empty(
        (data.shape[0], 3, n), device=data.device, dtype=torch.float32
    )
    safe = torch.empty(
        (data.shape[0],), device=data.device, dtype=torch.bool
    )
    _partial[(data.shape[0], triton.cdiv(n, 8))](
        selected_vectors,
        selected_values,
        products,
        gram,
        values,
        workspace,
        selected_count=selected_count,
        n=n,
        block_cols=8,
        num_warps=8,
        num_stages=1,
    )
    eps = torch.finfo(torch.float32).eps
    _final[(data.shape[0],)](
        workspace,
        values,
        matrix_scale,
        safe,
        matrix_scale.stride(0),
        eigen_limit=eigen_margin * 200.0 * float(n) * eps,
        ordering_limit=0.975 * 100.0 * float(n) * eps,
        n=n,
        num_warps=8,
        num_stages=1,
    )
    return safe


@torch.no_grad()
def baseline_safe(
    data,
    vectors,
    values,
    windows,
    adaptive_gap_count,
    eigen_margin,
    matrix_scale,
):
    selected_vectors, selected_values = select_columns(
        data, vectors, values, windows, adaptive_gap_count
    )
    residual = (
        data @ selected_vectors
        - selected_vectors * selected_values[:, None, :]
    )
    scale = matrix_scale.clamp_min(1.0e-30)
    eigen_score = residual.abs().sum(dim=1).amax(dim=1) / scale
    count = selected_vectors.shape[-1]
    eye = torch.eye(count, device=data.device, dtype=torch.float32)
    orthogonality_score = (
        selected_vectors.mT @ selected_vectors - eye
    ).abs().sum(dim=1).amax(dim=1)
    value_scale = values.abs().amax(dim=1, keepdim=True).clamp_min(1.0)
    ordering_score = (
        values[:, :-1] - values[:, 1:]
    ).amax(dim=1) / value_scale[:, 0]
    eps = torch.finfo(torch.float32).eps
    return (
        (eigen_score <= eigen_margin * 200.0 * data.shape[-1] * eps)
        & (orthogonality_score <= 0.002)
        & (ordering_score <= 0.975 * 100.0 * data.shape[-1] * eps)
        & torch.isfinite(eigen_score)
        & torch.isfinite(orthogonality_score)
        & torch.isfinite(ordering_score)
    )


DECISIONS = []


@torch.no_grad()
def candidate(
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
    if not supported(
        data,
        adaptive_gap_count,
        residual_probe_count,
        residual_probe_threshold,
        matrix_scale,
    ):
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
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    try:
        safe = fused_safe(
            data,
            vectors,
            values,
            windows,
            adaptive_gap_count,
            eigen_margin,
            matrix_scale,
        )
    finally:
        torch.set_float32_matmul_precision(previous)
    DECISIONS.append(safe.detach().clone())
    if bool(safe.all().item()):
        return vectors, values
    repair = ~safe
    exact_values, exact_vectors = torch.linalg.eigh(data[repair].contiguous())
    vectors = vectors.clone()
    values = values.clone()
    vectors[repair] = exact_vectors
    values[repair] = exact_values
    return vectors, values


@contextlib.contextmanager
def patch_candidate(enabled: bool):
    sub._certify_eigh_output = candidate if enabled else ORIGINAL
    try:
        yield
    finally:
        sub._certify_eigh_output = ORIGINAL


def make_matrix(route: str, global_seed: int | None):
    batch, n, cond, seed, case = SPECS[route]
    declared = seed if global_seed is None else _combine(seed, global_seed)
    kwargs = dict(
        batch=batch,
        n=n,
        cond=cond,
        seed=benchmark_input_seed(declared),
    )
    if case != "dense":
        kwargs["case"] = case
    return generate_input(**kwargs)


@torch.no_grad()
def run_parent(matrix, enabled):
    with patch_candidate(enabled):
        return sub.custom_kernel(matrix)


@torch.no_grad()
def capture_baseline(matrix):
    records = []

    def wrapper(data, vectors, values, windows=(), **kwargs):
        if supported(
            data,
            kwargs.get("adaptive_gap_count", 0),
            kwargs.get("residual_probe_count", 0),
            kwargs.get("residual_probe_threshold", 0.0),
            kwargs.get("matrix_scale"),
        ):
            previous = torch.get_float32_matmul_precision()
            torch.set_float32_matmul_precision("highest")
            try:
                safe = baseline_safe(
                    data,
                    vectors,
                    values,
                    windows,
                    kwargs.get("adaptive_gap_count", 0),
                    kwargs.get("eigen_margin", 0.975),
                    kwargs["matrix_scale"],
                )
            finally:
                torch.set_float32_matmul_precision(previous)
            records.append((safe.detach().clone(), (data, vectors, values, windows, kwargs)))
        return ORIGINAL(data, vectors, values, windows, **kwargs)

    sub._certify_eigh_output = wrapper
    try:
        output = sub.custom_kernel(matrix)
        torch.cuda.synchronize()
    finally:
        sub._certify_eigh_output = ORIGINAL
    if len(records) != 1:
        raise RuntimeError(f"expected one certificate, got {len(records)}")
    return output, records[0]


def timed(function):
    clear_l2_cache()
    torch.cuda.synchronize()
    start = time.perf_counter()
    output = function()
    torch.cuda.synchronize()
    result = (time.perf_counter() - start) * 1000.0
    del output
    return result


def pairs(production, fused, count, label):
    for function in (production, fused, fused, production):
        del_value = function()
        del del_value
    samples = {"production": [], "candidate": []}
    savings = []
    for index in range(count):
        arms = (
            (("production", production), ("candidate", fused))
            if index % 2 == 0
            else (("candidate", fused), ("production", production))
        )
        row = {}
        for name, function in arms:
            row[name] = timed(function)
            samples[name].append(row[name])
        savings.append(row["production"] - row["candidate"])
        print(label, index + 1, row, "saving", savings[-1], flush=True)
        require_hash(f"{label}_{index}")
    return {
        "pairs": count,
        "production_median_ms": statistics.median(samples["production"]),
        "candidate_median_ms": statistics.median(samples["candidate"]),
        "paired_saving_median_ms": statistics.median(savings),
        "wins": sum(value > 0 for value in savings),
        "samples": samples,
        "savings": savings,
    }


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--route", choices=tuple(SPECS), required=True)
    parser.add_argument("--stage-pairs", type=int, default=16)
    parser.add_argument("--parent-pairs", type=int, default=16)
    parser.add_argument("--rotations", action="store_true")
    args = parser.parse_args()
    require_hash("start")

    seeds = (None, *ROTATIONS) if args.rotations else (None,)
    checks = []
    actual = None
    stage_args = None
    for seed in seeds:
        matrix = make_matrix(args.route, seed)
        baseline_output, (reference_safe, captured) = capture_baseline(matrix)
        DECISIONS.clear()
        candidate_output = run_parent(matrix, True)
        torch.cuda.synchronize()
        if len(DECISIONS) != 1:
            raise RuntimeError(f"expected one candidate decision, got {len(DECISIONS)}")
        candidate_safe = DECISIONS.pop()
        check = check_implementation(matrix, candidate_output)
        row = {
            "global_seed": seed,
            "decision_parity": bool(torch.equal(reference_safe, candidate_safe)),
            "reference_repairs": torch.nonzero(~reference_safe)[:, 0].cpu().tolist(),
            "candidate_repairs": torch.nonzero(~candidate_safe)[:, 0].cpu().tolist(),
            "output_bitwise": bool(
                torch.equal(baseline_output[0], candidate_output[0])
                and torch.equal(baseline_output[1], candidate_output[1])
            ),
            "checker": check,
            "finite": bool(
                torch.isfinite(candidate_output[0]).all().item()
                and torch.isfinite(candidate_output[1]).all().item()
            ),
        }
        checks.append(row)
        print("check", row, flush=True)
        if seed is None:
            actual = matrix
            stage_args = captured
        require_hash(f"check_{seed}")

    data, vectors, values, windows, kwargs = stage_args
    stage = pairs(
        lambda: ORIGINAL(data, vectors, values, windows, **kwargs),
        lambda: candidate(data, vectors, values, windows, **kwargs),
        args.stage_pairs,
        "stage",
    )
    parent = pairs(
        lambda: run_parent(actual, False),
        lambda: run_parent(actual, True),
        args.parent_pairs,
        "parent",
    )
    require_hash("finish")
    result = {
        "experiment": "E670 shared supplied-scale certificate reduction",
        "route": args.route,
        "source_hash": source_hash(),
        "checks": checks,
        "stage": stage,
        "parent": parent,
        "projected_full13_factor": math.exp(
            math.log(
                parent["candidate_median_ms"]
                / parent["production_median_ms"]
            )
            / 13.0
        ),
    }
    output = ROOT / (
        f"results/{OUTPUT_PREFIX}_{args.route}_shared_certificate.json"
    )
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
