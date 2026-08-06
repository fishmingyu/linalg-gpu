"""E1429: current E1383 exact31 production phase ledger."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import statistics

import torch

import submission as sub
from reference import check_implementation
from research import e1393_exact31_dense_owned_refresh as screen
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = screen.EXPECTED
OUTPUT = ROOT / "results/e1429_current_exact31_phase.json"


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


@torch.no_grad()
def phases(matrix):
    labels = (
        "native_classify_pack", "dense_to_band32", "band32_chase",
        "tridiag_solve", "sparse_wy_replay", "dense_panel_replay",
        "adaptive_newton", "normalize", "scatter",
    )
    events = [torch.cuda.Event(True) for _ in range(len(labels) + 1)]
    events[0].record()
    native_band = sub._e549_native_band32_mask(matrix)
    dense_mask = ~native_band
    dense_input = matrix[dense_mask].contiguous()
    band_input = matrix[native_band].contiguous()
    dense_count = dense_input.shape[0]
    events[1].record()
    if dense_count:
        reduced, panels = sub.dense_to_band32(
            dense_input, precision="tf32", save_panels=True,
            symmetric_update=True, cluster_gram=True,
        )
    else:
        reduced, panels = dense_input, []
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
    dense_vectors = vectors[:dense_count]
    if dense_count:
        sub.dense_panel_backtransform(
            dense_vectors, panels, precision="tf32"
        )
    events[6].record()
    gram = vectors.mT @ vectors
    risk = sub._e1378_exact1024_gram_affine_risk(gram)
    vectors = vectors @ gram
    if bool(risk.any().item()):
        mask = risk != 0
        repaired = vectors[mask].contiguous()
        for _ in range(3):
            repair_gram = repaired.mT @ repaired
            repair_gram.mul_(-0.5)
            repair_gram.diagonal(dim1=-2, dim2=-1).add_(1.5)
            repaired = repaired @ repair_gram
        vectors[mask] = repaired
    events[7].record()
    vectors = sub.normalize_columns_(vectors)
    events[8].record()
    dense_vectors = vectors[:dense_count]
    output_vectors = torch.empty_like(matrix)
    output_values = torch.empty(matrix.shape[:-1], device=matrix.device)
    output_vectors[dense_mask] = dense_vectors
    output_values[dense_mask] = values[:dense_count]
    output_vectors[native_band] = vectors[dense_count:]
    output_values[native_band] = values[dense_count:]
    events[9].record(); events[-1].synchronize()
    torch.set_float32_matmul_precision(previous)
    elapsed = {
        label: float(events[i].elapsed_time(events[i + 1]))
        for i, label in enumerate(labels)
    }
    return (output_vectors, output_values), elapsed, int(risk.sum().item())


@torch.no_grad()
def elapsed(function):
    clear_l2_cache()
    begin, end = torch.cuda.Event(True), torch.cuda.Event(True)
    begin.record(); output = function(); end.record(); end.synchronize()
    value = float(begin.elapsed_time(end)); del output
    return value


@torch.no_grad()
def main():
    if digest() != EXPECTED:
        raise RuntimeError(digest())
    exact, profiles, counts = screen.exact_input_and_profiles()
    output, _, risk = phases(exact)
    checker = list(check_implementation(exact, output))
    rows = [phases(exact)[1] for _ in range(9)]
    medians = {
        key: statistics.median(row[key] for row in rows)
        for key in rows[0]
    }
    parent = [elapsed(lambda: sub._e549_owned_exact1024(exact))
              for _ in range(11)]
    result = {
        "experiment": "E1429 current exact31 phase ledger",
        "submission_sha256": EXPECTED,
        "route_counts": counts,
        "profiles": profiles,
        "checker": checker,
        "risk_rows": risk,
        "phase_samples_ms": rows,
        "phase_medians_ms": medians,
        "phase_sum_ms": sum(medians.values()),
        "parent_samples_ms": parent,
        "parent_median_ms": statistics.median(parent),
        "submission_sha256_at_finish": digest(),
        "submission_modified": False,
    }
    print(json.dumps(result, indent=2), flush=True)
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
