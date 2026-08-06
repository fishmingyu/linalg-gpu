"""E829: hybrid production-order / cluster4 Gram-T32 panels.

E822's cluster4 kernel saves 3.07 ms over all 31 dense-to-band panels, but
the changed FP32 reduction association accumulates to an exact31 residual of
252 (gate 200).  This sweep uses cluster4 only for a prefix or suffix of the
panel sequence, retaining production order elsewhere, and checks the actual
exact31 invariant before timing any candidate.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
from pathlib import Path
import statistics

import torch

import submission as sub
from eval import _combine
from reference import check_implementation, generate_input
from research import e822_cluster_resident_gram_t32 as base
from research import e822_standalone_cluster_gram_t32 as standalone
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
EXPECTED_HASH = "504cd8ce463dc221440f521fd96da83f05715e42c236615fe0e5512248796841"
OUTPUT = ROOT / "results/e829_mixed1024_hybrid_cluster_gram.json"
ORIGINAL_EXACT = sub._e549_owned_exact1024
PANELS = 31


def source_hash():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def matrix_for(rotation=None):
    declared = base.DECLARED_SEED if rotation is None else _combine(base.DECLARED_SEED, rotation)
    return generate_input(60, base.N, 2, benchmark_input_seed(declared), "mixed")


def exact_input(matrix):
    _, _, _, mask = base.route_masks(matrix)
    return matrix[mask].contiguous()


def selector(mode, count, panel_id):
    if mode == "prefix":
        return panel_id < count
    if mode == "suffix":
        return panel_id >= PANELS - count
    if mode == "interleave":
        return panel_id % 2 == 1 and panel_id < 2 * count
    if mode == "single":
        return panel_id == count
    raise ValueError(mode)


@torch.no_grad()
def dense_to_band32(matrix, mode, count):
    batch, n, _ = matrix.shape
    reduced = matrix.clone()
    qr_output = torch.empty_like(matrix)
    tau = torch.empty((batch, n), device=matrix.device, dtype=torch.float32)
    panels = []
    for panel_id, panel_start in enumerate(range(0, n - base.BLOCK, base.BLOCK)):
        active_start = panel_start + base.BLOCK
        rows = n - active_start
        v32 = torch.empty((batch, base.BLOCK, rows), device=matrix.device, dtype=torch.float32).transpose(1, 2)
        v16 = torch.empty((batch, base.BLOCK, rows), device=matrix.device, dtype=torch.float16).transpose(1, 2)
        sub._panel_kernels(n)[panel_id].launch(
            grid=(batch * 2, 1, 1), block=(128, 1, 1),
            shared_mem=base.panel_shared_bytes(rows, False),
            args=(reduced[:, active_start:, panel_start:panel_start + base.BLOCK],
                  qr_output[:, active_start:, panel_start:panel_start + base.BLOCK],
                  tau[:, panel_start:panel_start + base.BLOCK], v32, v16))
        if rows == base.BLOCK:
            v32 = base.reconstruct_final_v(qr_output, active_start)
        triangular = torch.empty((batch, base.BLOCK, base.BLOCK), device=matrix.device, dtype=torch.float32)
        if selector(mode, count, panel_id):
            standalone.kernels()[4].launch(
                grid=(batch * 4, 1, 1), block=(512, 1, 1), shared_mem=standalone.SHARED_BYTES,
                args=(v32, tau[:, panel_start:panel_start + base.BLOCK], triangular, rows, n))
        else:
            sub._e197_fused_gram_t32_kernel().launch(
                grid=(batch, 1, 1), block=(512, 1, 1),
                shared_mem=(2 * 32 * 32 + 16 * 16) * 4,
                args=(v32, tau[:, panel_start:panel_start + base.BLOCK], triangular, rows, n))
        reduced = sub._e549_symmetric_compact_block_update(
            reduced, v32, triangular, active_start=active_start, precision="tf32")
        panels.append((active_start, v32, triangular))
    return reduced, panels


@torch.no_grad()
def candidate_exact(matrix, mode, count):
    native_band = sub._e549_native_band32_mask(matrix)
    dense_mask = ~native_band
    dense_input = matrix[dense_mask].contiguous()
    band_input = matrix[native_band].contiguous()
    reduced, panels = dense_to_band32(dense_input, mode, count) if dense_input.shape[0] else (dense_input, [])
    band = torch.cat((reduced, band_input), dim=0)
    dense_count = dense_input.shape[0]
    tridiagonal, reflectors = sub._e549_band32_to_tridiagonal_n1024(band)
    vectors, values = sub._e549_tridiag_solve1024(tridiagonal)
    previous = torch.get_float32_matmul_precision()
    try:
        torch.set_float32_matmul_precision("high")
        vectors = sub._e549_sparse_wy1024_replay(vectors, reflectors)
        for _ in range(2):
            gram = vectors.mT @ vectors
            gram.mul_(-0.5); gram.diagonal(dim1=-2, dim2=-1).add_(1.5)
            vectors = vectors @ gram
    finally:
        torch.set_float32_matmul_precision(previous)
    dense_vectors = sub.dense_panel_backtransform(vectors[:dense_count].contiguous(), panels, precision="highest") if dense_count else vectors[:0]
    output_vectors = torch.empty_like(matrix)
    output_values = torch.empty(matrix.shape[:-1], device=matrix.device)
    output_vectors[dense_mask] = dense_vectors; output_values[dense_mask] = values[:dense_count]
    output_vectors[native_band] = vectors[dense_count:]; output_values[native_band] = values[dense_count:]
    return output_vectors, output_values


@contextlib.contextmanager
def patched(mode=None, count=0):
    if mode is None:
        sub._e549_owned_exact1024 = ORIGINAL_EXACT
    else:
        sub._e549_owned_exact1024 = lambda matrix: candidate_exact(matrix, mode, count)
    try:
        yield
    finally:
        sub._e549_owned_exact1024 = ORIGINAL_EXACT


@torch.no_grad()
def parent(matrix, mode=None, count=0):
    with patched(mode, count):
        return sub.custom_kernel(matrix)


def elapsed(function):
    clear_l2_cache(); begin, end = torch.cuda.Event(True), torch.cuda.Event(True)
    begin.record(); output = function(); end.record(); end.synchronize()
    value = float(begin.elapsed_time(end)); del output
    return value


def paired(old, new, pairs=16):
    old(); new(); new(); old(); a, b, savings = [], [], []
    for index in range(pairs):
        order = ((False, old), (True, new)) if not index & 1 else ((True, new), (False, old))
        row = {}
        for label, function in order:
            row[label] = elapsed(function)
        a.append(row[False]); b.append(row[True]); savings.append(row[False] - row[True])
    return {"old_median_ms": statistics.median(a), "new_median_ms": statistics.median(b),
            "paired_saving_median_ms": statistics.median(savings),
            "new_wins": sum(x > 0 for x in savings), "old_samples_ms": a,
            "new_samples_ms": b, "paired_savings_ms": savings}


@torch.no_grad()
def main():
    if source_hash() != EXPECTED_HASH: raise RuntimeError(source_hash())
    if int(torch.cuda.current_stream().cuda_stream) != int(torch.cuda.default_stream().cuda_stream): raise RuntimeError("default stream required")
    standalone.kernels()
    matrix = matrix_for(); exact = exact_input(matrix)
    sweep = []
    for mode in ("prefix", "suffix", "interleave"):
        counts = (4, 8, 12, 16, 20, 24, 28) if mode != "interleave" else (4, 8, 12, 15)
        for count in counts:
            checker = list(check_implementation(exact, candidate_exact(exact, mode, count)))
            row = {"mode": mode, "cluster_panels": count, "checker": checker}
            sweep.append(row); print(row, flush=True)
    passing = [row for row in sweep if row["checker"][0]]
    # Keep a two-panel numerical safety margin below the most aggressive pass.
    selected = None
    if passing:
        best = max(passing, key=lambda row: row["cluster_panels"])
        candidates = [row for row in passing if row["mode"] == best["mode"] and row["cluster_panels"] <= best["cluster_panels"] - 2]
        selected = max(candidates or [best], key=lambda row: row["cluster_panels"])
    exact_timing = parent_timing = None; rotations = []
    if selected is not None:
        mode, count = selected["mode"], selected["cluster_panels"]
        exact_timing = paired(lambda: ORIGINAL_EXACT(exact), lambda: candidate_exact(exact, mode, count))
        candidate_parent = parent(matrix, mode, count)
        selected["parent_checker"] = list(check_implementation(matrix, candidate_parent))
        if selected["parent_checker"][0] and exact_timing["paired_saving_median_ms"] >= 0.5:
            parent_timing = paired(lambda: parent(matrix), lambda: parent(matrix, mode, count))
            if parent_timing["paired_saving_median_ms"] >= 0.5:
                for rotation in (17, 5907, 99173, 20260703, 271828, 314159):
                    local = matrix_for(rotation); checker = list(check_implementation(local, parent(local, mode, count)))
                    rotations.append({"rotation": rotation, "checker": checker}); print(rotations[-1], flush=True)
                    if not checker[0]: break
    result = {"experiment": "E829 mixed1024 hybrid cluster Gram", "submission_sha256": EXPECTED_HASH,
              "sweep": sweep, "selected": selected, "exact_timing": exact_timing,
              "parent_timing": parent_timing, "rotations": rotations,
              "submission_sha256_at_finish": source_hash(), "submission_modified": False}
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n"); print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__": main()
