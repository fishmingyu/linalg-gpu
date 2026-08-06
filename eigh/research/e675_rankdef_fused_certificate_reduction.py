"""Fuse rankdef512 certificate reductions while preserving GEMMs and gates."""

from __future__ import annotations

import contextlib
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
EXPECTED_HASH = "abf45789e98c31ae52e17cdaeb516df02141adfb696eaede58cd35660bf98f4b"
ORIGINAL = sub._e204_certify_rankdef512_output
WINDOWS = ((1, 4, -5, 6), (7, 16, -5, 6), (5, 8, -5, 6), (13, 16, -5, 6))
SELECTED = 44


def source_hash():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


@triton.jit
def partial_kernel(
    selected,
    selected_values,
    products,
    gram,
    values,
    compressed_residual,
    workspace,
    n: tl.constexpr,
    selected_count: tl.constexpr,
    block_cols: tl.constexpr,
):
    batch = tl.program_id(0)
    tile = tl.program_id(1)
    columns = tile * block_cols + tl.arange(0, block_cols)
    column_mask = columns < n
    rows = tl.arange(0, n)

    selected_mask = columns < selected_count
    # ``products`` is the packed 4 source + 4 compressed + 44 selected RHS
    # GEMM output.  Consume it at its real 52-column stride and avoid making
    # non-contiguous source/selected views look contiguous.
    packed_count: tl.constexpr = selected_count + 8
    product_tile = tl.load(
        products + batch * n * packed_count
        + rows[:, None] * packed_count + 8 + columns[None, :],
        mask=selected_mask[None, :], other=0.0,
    )
    vector_tile = tl.load(
        selected + batch * n * selected_count
        + rows[:, None] * selected_count + columns[None, :],
        mask=selected_mask[None, :], other=0.0,
    )
    local_values = tl.load(
        selected_values + batch * selected_count + columns,
        mask=selected_mask, other=0.0,
    )
    residual_l1 = tl.sum(
        tl.abs(product_tile - vector_tile * local_values[None, :]), axis=0
    )

    gram_rows = tl.arange(0, 64)
    gram_tile = tl.load(
        gram + batch * selected_count * selected_count
        + gram_rows[:, None] * selected_count + columns[None, :],
        mask=(gram_rows[:, None] < selected_count) & selected_mask[None, :],
        other=0.0,
    )
    gram_tile -= tl.where(
        (gram_rows[:, None] == columns[None, :]) & selected_mask[None, :],
        1.0, 0.0,
    )
    orthogonality_l1 = tl.sum(tl.abs(gram_tile), axis=0)

    left = tl.load(
        values + batch * n + columns,
        mask=column_mask, other=-float("inf"),
    )
    right = tl.load(
        values + batch * n + columns + 1,
        mask=(columns + 1) < n, other=float("inf"),
    )
    ordering_error = left - right

    probe_mask = columns < 4
    source = tl.load(
        products + batch * n * packed_count
        + rows[:, None] * packed_count + columns[None, :],
        mask=probe_mask[None, :], other=0.0,
    )
    compressed = tl.load(
        compressed_residual + batch * n * 4
        + rows[:, None] * 4 + columns[None, :],
        mask=probe_mask[None, :], other=0.0,
    )
    source_norm2 = tl.sum(source * source, axis=0)
    residual_norm2 = tl.sum(compressed * compressed, axis=0)

    base = batch * 5 * n + columns
    tl.store(workspace + base, residual_l1, mask=column_mask)
    tl.store(workspace + base + n, orthogonality_l1, mask=column_mask)
    tl.store(workspace + base + 2 * n, ordering_error, mask=column_mask)
    tl.store(workspace + base + 3 * n, residual_norm2, mask=column_mask)
    tl.store(workspace + base + 4 * n, source_norm2, mask=column_mask)


@triton.jit
def final_kernel(
    workspace,
    values,
    matrix_scale,
    safe,
    scores,
    n: tl.constexpr,
    eigen_limit: tl.constexpr,
    ordering_limit: tl.constexpr,
):
    batch = tl.program_id(0)
    columns = tl.arange(0, n)
    base = batch * 5 * n + columns
    scale = tl.maximum(tl.load(matrix_scale + batch), 1.0e-30)
    eigen_score = tl.max(tl.load(workspace + base), axis=0) / scale
    orthogonality_score = tl.max(tl.load(workspace + base + n), axis=0)
    ordering_error = tl.max(tl.load(workspace + base + 2 * n), axis=0)
    value_scale = tl.maximum(
        tl.max(tl.abs(tl.load(values + batch * n + columns)), axis=0), 1.0
    )
    ordering_score = ordering_error / value_scale
    residual_norm = tl.sqrt(
        tl.max(tl.load(workspace + base + 3 * n), axis=0)
    )
    source_norm = tl.sqrt(
        tl.max(tl.load(workspace + base + 4 * n), axis=0)
    )
    probe_score = residual_norm / tl.maximum(source_norm, 1.0e-30)
    decision = (
        (eigen_score <= eigen_limit)
        & (orthogonality_score <= 0.002)
        & (ordering_score <= ordering_limit)
        & (probe_score <= 5.0e-3)
        & (eigen_score == eigen_score)
        & (orthogonality_score == orthogonality_score)
        & (ordering_score == ordering_score)
        & (probe_score == probe_score)
        & (tl.abs(eigen_score) < float("inf"))
        & (tl.abs(orthogonality_score) < float("inf"))
        & (tl.abs(ordering_score) < float("inf"))
        & (tl.abs(probe_score) < float("inf"))
    )
    tl.store(safe + batch, decision)
    score_base = batch * 4
    tl.store(scores + score_base, eigen_score)
    tl.store(scores + score_base + 1, orthogonality_score)
    tl.store(scores + score_base + 2, ordering_score)
    tl.store(scores + score_base + 3, probe_score)


def indices(device):
    chunks = []
    for numerator, denominator, left, right in WINDOWS:
        center = numerator * 512 // denominator
        chunks.append(torch.arange(center + left, center + right, device=device))
    return torch.cat(chunks)


@torch.no_grad()
def fused_decision(data, vectors, values, matrix_scale):
    selected_indices = indices(data.device)
    selected = vectors.index_select(2, selected_indices)
    selected_values = values.index_select(1, selected_indices)
    probes = sub._rademacher_probes(512, 4, data.device)
    probe_rhs = probes[None].expand(data.shape[0], -1, -1)
    scaled_rhs = values[:, :, None] * probe_rhs
    q_products = vectors @ torch.cat((probe_rhs, scaled_rhs), dim=2)
    compressed = q_products[:, :, :4]
    compressed_scaled = q_products[:, :, 4:]
    packed_rhs = torch.cat((probe_rhs, compressed, selected), dim=2)
    products = data @ packed_rhs
    compressed_residual = products[:, :, 4:8] - compressed_scaled
    gram = selected.mT @ selected
    workspace = torch.empty((data.shape[0], 5, 512), device=data.device)
    safe = torch.empty((data.shape[0],), device=data.device, dtype=torch.bool)
    scores = torch.empty((data.shape[0], 4), device=data.device)
    partial_kernel[(data.shape[0], triton.cdiv(512, 8))](
        selected, selected_values, products, gram, values,
        compressed_residual, workspace,
        n=512, selected_count=SELECTED, block_cols=8,
        num_warps=8, num_stages=1,
    )
    eps = torch.finfo(torch.float32).eps
    final_kernel[(data.shape[0],)](
        workspace, values, matrix_scale, safe, scores,
        n=512,
        eigen_limit=0.975 * 200.0 * 512.0 * eps,
        ordering_limit=0.975 * 100.0 * 512.0 * eps,
        num_warps=8, num_stages=1,
    )
    return safe, scores


@torch.no_grad()
def candidate(data, vectors, values, matrix_scale=None):
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    try:
        if matrix_scale is None:
            matrix_scale = data.abs().sum(dim=1).amax(dim=1)
        safe, _ = fused_decision(
            data, vectors, values, matrix_scale.clamp_min(1.0e-30)
        )
    finally:
        torch.set_float32_matmul_precision(previous)
    if bool(safe.all().item()):
        return vectors, values
    repair = ~safe
    exact_values, exact_vectors = torch.linalg.eigh(data[repair].contiguous())
    vectors = vectors.clone(); values = values.clone()
    vectors[repair] = exact_vectors; values[repair] = exact_values
    return vectors, values


@contextlib.contextmanager
def variant(use_candidate):
    sub._e204_certify_rankdef512_output = candidate if use_candidate else ORIGINAL
    try:
        yield
    finally:
        sub._e204_certify_rankdef512_output = ORIGINAL


def matrix_for(global_seed=None):
    declared = 770003
    if global_seed is not None:
        declared = _combine(declared, global_seed)
    return generate_input(640, 512, 0, benchmark_input_seed(declared), "rankdef")


@torch.no_grad()
def parent(matrix, use_candidate):
    with variant(use_candidate):
        return sub.custom_kernel(matrix)


def elapsed(function):
    clear_l2_cache()
    begin = torch.cuda.Event(True); end = torch.cuda.Event(True)
    begin.record(); output = function(); end.record(); end.synchronize()
    value = float(begin.elapsed_time(end)); del output
    return value


def paired(old, new, pairs):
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
    seeds = (None, 17, 5907, 99173, 20260703, 1, 65536)
    checks = []
    for seed in seeds:
        matrix = matrix_for(seed)
        production = parent(matrix, False)
        trial = parent(matrix, True)
        checker = check_implementation(matrix, trial)
        parity = torch.equal(production[0], trial[0]) and torch.equal(production[1], trial[1])
        checks.append({"seed": seed, "checker": checker, "output_bitwise": parity})
        print(seed, checker, "bitwise", parity, flush=True)
        if not checker[0] or not parity:
            break
    stage = parent32 = None
    if len(checks) == len(seeds) and all(row["checker"][0] and row["output_bitwise"] for row in checks):
        matrix = matrix_for()
        vectors, values = sub._rankdef_eigh_512_guarded(matrix)
        scale = matrix.abs().sum(dim=1).amax(dim=1)
        stage = paired(
            lambda: ORIGINAL(matrix, vectors, values, scale),
            lambda: candidate(matrix, vectors, values, scale),
            24,
        )
        parent32 = paired(lambda: parent(matrix, False), lambda: parent(matrix, True), 32)
        print("stage", stage, flush=True); print("parent", parent32, flush=True)
    result = {
        "experiment": "E675 rankdef fused certificate reductions",
        "source_hash": EXPECTED_HASH,
        "checks": checks,
        "stage24": stage,
        "parent32": parent32,
        "source_hash_after": source_hash(),
    }
    (ROOT / "results/e675_rankdef_fused_certificate_reduction.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
