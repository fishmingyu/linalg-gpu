"""E909: source-locked mixed1024 route and exact31 phase ledger."""

from __future__ import annotations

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
from utils import clear_l2_cache


EXPECTED_HASH = "c3be9baf95931906ec5690023e1bc14b5573d32cec96ce646b8b21252b0faf65"


def route_masks(data):
    flags, repeated, _, stats = sub._e094_fused_n1024_route(data)
    trace = stats[:, 0]
    frobenius2 = stats[:, 1].clamp_min(1.0e-30)
    dynamic = stats[:, 3] / stats[:, 2].clamp_min(1.0e-30)
    ratio = trace / frobenius2.sqrt()
    dense = (
        (dynamic > 1.0e3)
        & (dynamic < 1.0e6)
        & (ratio.abs() < 0.5)
    )
    clustered = (dynamic < 1.01) & (ratio > 1.0) & ~repeated
    repeated = repeated & ~(dense | clustered)
    exact = ~(dense | repeated | clustered)
    return int(flags), dense, repeated, clustered, exact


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


@torch.no_grad()
def exact_phases(matrix):
    events = [torch.cuda.Event(True) for _ in range(10)]
    events[0].record()
    native = sub._e549_native_band32_mask(matrix)
    dense = matrix[~native].contiguous()
    band_input = matrix[native].contiguous()
    events[1].record()
    reduced, panels = sub.dense_to_band32(
        dense,
        precision="tf32",
        save_panels=True,
        symmetric_update=True,
        cluster_gram=True,
    )
    band = torch.cat((reduced, band_input), dim=0)
    events[2].record()
    tridiagonal, reflectors = sub._e549_band32_to_tridiagonal_n1024(band)
    events[3].record()
    vectors, values = sub._e549_tridiag_solve1024(tridiagonal)
    events[4].record()
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("high")
    vectors = sub._e549_sparse_wy1024_replay(vectors, reflectors)
    events[5].record()
    for event in (6, 7):
        gram = vectors.mT @ vectors
        gram.mul_(-0.5)
        gram.diagonal(dim1=-2, dim2=-1).add_(1.5)
        vectors = vectors @ gram
        events[event].record()
    torch.set_float32_matmul_precision(previous)
    dense_vectors = sub.dense_panel_backtransform(
        vectors[: dense.shape[0]].contiguous(),
        panels,
        precision="highest",
    )
    events[8].record()
    output_vectors = torch.empty_like(matrix)
    output_values = torch.empty(matrix.shape[:-1], device=matrix.device)
    output_vectors[~native] = dense_vectors
    output_values[~native] = values[: dense.shape[0]]
    output_vectors[native] = vectors[dense.shape[0] :]
    output_values[native] = values[dense.shape[0] :]
    events[9].record()
    events[-1].synchronize()
    labels = (
        "classify_pack",
        "dense_to_band32",
        "band32_chase",
        "tridiag_solve",
        "h64_replay",
        "polar1",
        "polar2",
        "dense_panel_replay",
        "scatter",
    )
    phases = {
        label: float(events[i].elapsed_time(events[i + 1]))
        for i, label in enumerate(labels)
    }
    return (output_vectors, output_values), phases


@torch.no_grad()
def main():
    digest = hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()
    if digest != EXPECTED_HASH:
        raise RuntimeError(f"source drift: {digest}")
    data = generate_input(
        60, 1024, 2, benchmark_input_seed(770002), "mixed"
    )
    flags, dense, repeated, clustered, exact = route_masks(data)
    exact_data = data[exact].contiguous()
    native = sub._e549_native_band32_mask(exact_data)
    # Compile and warm every current stage before the ledger.
    output, _ = exact_phases(exact_data)
    exact_checker = list(check_implementation(exact_data, output))
    sub.custom_kernel(data)
    torch.cuda.synchronize()
    phase_rows = [exact_phases(exact_data)[1] for _ in range(7)]
    parent_samples = [elapsed(lambda: sub.custom_kernel(data)) for _ in range(9)]
    labels = tuple(phase_rows[0])
    medians = {
        label: statistics.median(row[label] for row in phase_rows)
        for label in labels
    }
    result = {
        "experiment": "E909 mixed1024 current phase ledger",
        "submission_sha256": digest,
        "route_flags": flags,
        "route_counts": {
            "dense": int(dense.sum()),
            "repeated": int(repeated.sum()),
            "clustered": int(clustered.sum()),
            "exact": int(exact.sum()),
            "exact_native_band": int(native.sum()),
            "exact_dense_reduced": int((~native).sum()),
        },
        "exact_checker": exact_checker,
        "phase_samples_ms": phase_rows,
        "phase_medians_ms": medians,
        "phase_sum_ms": sum(medians.values()),
        "parent_samples_ms": parent_samples,
        "parent_median_ms": statistics.median(parent_samples),
    }
    path = ROOT / "results/e909_mixed1024_current_profile_c3be9baf.json"
    path.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
