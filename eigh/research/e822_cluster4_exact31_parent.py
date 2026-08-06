"""E822 cluster4 standalone Gram/T32 exact31 and parent continuation."""

from __future__ import annotations

import contextlib
import json
import os
from pathlib import Path
import statistics
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import submission as sub
from eval import _combine
from reference import check_implementation, generate_input
from research import e822_cluster_resident_gram_t32 as base
from research import e822_standalone_cluster_gram_t32 as standalone
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


CLUSTER = int(os.environ.get("E822_CLUSTER", "4"))
if CLUSTER not in standalone.CLUSTERS:
    raise ValueError(f"unsupported E822 cluster size: {CLUSTER}")
OUTPUT = ROOT / f"results/e822_cluster{CLUSTER}_exact31_parent.json"
LOG = ROOT / f"results/e822_cluster{CLUSTER}_exact31_parent.log"
PAIRS = 16
ROTATIONS = (17, 5907, 99173, 20260703)
ORIGINAL_EXACT = sub._e549_owned_exact1024


@torch.no_grad()
def candidate_dense_to_band32(matrix: torch.Tensor):
    batch, n, _ = matrix.shape
    reduced = matrix.clone()
    qr_output = torch.empty_like(matrix)
    tau = torch.empty((batch, n), device=matrix.device, dtype=torch.float32)
    panels = []
    for panel_id, panel_start in enumerate(range(0, n - base.BLOCK, base.BLOCK)):
        active_start = panel_start + base.BLOCK
        rows = n - active_start
        v32 = torch.empty(
            (batch, base.BLOCK, rows), device=matrix.device, dtype=torch.float32
        ).transpose(1, 2)
        v16 = torch.empty(
            (batch, base.BLOCK, rows), device=matrix.device, dtype=torch.float16
        ).transpose(1, 2)
        sub._panel_kernels(n)[panel_id].launch(
            grid=(batch * 2, 1, 1),
            block=(128, 1, 1),
            shared_mem=base.panel_shared_bytes(rows, False),
            args=(
                reduced[:, active_start:, panel_start : panel_start + base.BLOCK],
                qr_output[:, active_start:, panel_start : panel_start + base.BLOCK],
                tau[:, panel_start : panel_start + base.BLOCK],
                v32,
                v16,
            ),
        )
        if rows == base.BLOCK:
            v32 = base.reconstruct_final_v(qr_output, active_start)
        triangular = torch.empty(
            (batch, base.BLOCK, base.BLOCK),
            device=matrix.device,
            dtype=torch.float32,
        )
        standalone.kernels()[CLUSTER].launch(
            grid=(batch * CLUSTER, 1, 1),
            block=(512, 1, 1),
            shared_mem=standalone.SHARED_BYTES,
            args=(
                v32,
                tau[:, panel_start : panel_start + base.BLOCK],
                triangular,
                rows,
                n,
            ),
        )
        reduced = sub._e549_symmetric_compact_block_update(
            reduced,
            v32,
            triangular,
            active_start=active_start,
            precision="tf32",
        )
        panels.append((active_start, v32, triangular))
    return reduced, panels


@torch.no_grad()
def candidate_exact(matrix: torch.Tensor):
    native_band = sub._e549_native_band32_mask(matrix)
    dense_mask = ~native_band
    dense_input = matrix[dense_mask].contiguous()
    band_input = matrix[native_band].contiguous()
    if dense_input.shape[0]:
        reduced, panels = candidate_dense_to_band32(dense_input)
    else:
        reduced, panels = dense_input, []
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
            gram.mul_(-0.5)
            gram.diagonal(dim1=-2, dim2=-1).add_(1.5)
            vectors = vectors @ gram
    finally:
        torch.set_float32_matmul_precision(previous)
    dense_vectors = (
        sub.dense_panel_backtransform(
            vectors[:dense_count].contiguous(), panels, precision="highest"
        )
        if dense_count else vectors[:0]
    )
    output_vectors = torch.empty_like(matrix)
    output_values = torch.empty(matrix.shape[:-1], device=matrix.device)
    output_vectors[dense_mask] = dense_vectors
    output_values[dense_mask] = values[:dense_count]
    output_vectors[native_band] = vectors[dense_count:]
    output_values[native_band] = values[dense_count:]
    return output_vectors, output_values


@contextlib.contextmanager
def patched(candidate: bool):
    sub._e549_owned_exact1024 = candidate_exact if candidate else ORIGINAL_EXACT
    try:
        yield
    finally:
        sub._e549_owned_exact1024 = ORIGINAL_EXACT


@torch.no_grad()
def parent_call(data, candidate: bool):
    with patched(candidate):
        return sub.custom_kernel(data)


def elapsed(function):
    clear_l2_cache()
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    begin.record(); output = function(); end.record(); end.synchronize()
    value = float(begin.elapsed_time(end)); del output
    return value


@torch.no_grad()
def paired(data):
    old_fn = lambda: parent_call(data, False)
    new_fn = lambda: parent_call(data, True)
    old_fn(); new_fn(); new_fn(); old_fn(); torch.cuda.synchronize()
    old, new, savings = [], [], []
    for index in range(PAIRS):
        order = ((False, old_fn), (True, new_fn))
        if index & 1:
            order = tuple(reversed(order))
        row = {}
        for label, function in order:
            row[label] = elapsed(function)
        old.append(row[False]); new.append(row[True]); savings.append(row[False] - row[True])
        print(
            f"pair={index + 1:02d}/{PAIRS} old={old[-1]:.6f} "
            f"new={new[-1]:.6f} saving={savings[-1]:.6f}",
            flush=True,
        )
    return {
        "pairs": PAIRS,
        "production_median_ms": statistics.median(old),
        "candidate_median_ms": statistics.median(new),
        "paired_saving_median_ms": statistics.median(savings),
        "candidate_wins": sum(value > 0 for value in savings),
        "production_samples_ms": old,
        "candidate_samples_ms": new,
        "paired_savings_ms": savings,
    }


@torch.no_grad()
def main():
    base.assert_hash("parent_start")
    env_start = base.environment("parent_start")
    standalone.kernels()
    data = generate_input(
        60, base.N, 2, benchmark_input_seed(base.DECLARED_SEED), "mixed"
    )
    _, _, _, exact_mask = base.route_masks(data)
    exact = data[exact_mask].contiguous()
    production_exact = ORIGINAL_EXACT(exact)
    candidate_output = candidate_exact(exact)
    production_parent = parent_call(data, False)
    candidate_parent = parent_call(data, True)
    correctness = {
        "production_exact31": list(check_implementation(exact, production_exact)),
        "candidate_exact31": list(check_implementation(exact, candidate_output)),
        "production_parent60": list(check_implementation(data, production_parent)),
        "candidate_parent60": list(check_implementation(data, candidate_parent)),
        "candidate_finite": bool(
            all(torch.isfinite(item).all().item() for item in candidate_output)
        ),
    }
    del production_exact, candidate_output, production_parent, candidate_parent
    if not correctness["candidate_exact31"][0] or not correctness["candidate_parent60"][0]:
        timing = None
        rotations = []
    else:
        timing = paired(data)
        rotations = []
        for rotation in ROTATIONS:
            declared = _combine(base.DECLARED_SEED, rotation)
            rotated = generate_input(
                60, base.N, 2, benchmark_input_seed(declared), "mixed"
            )
            output = parent_call(rotated, True)
            checker = list(check_implementation(rotated, output))
            rotations.append({"rotation": rotation, "checker": checker})
            print(f"rotation={rotation} checker={checker}", flush=True)
            if not checker[0]:
                break

    result = {
        "experiment": f"E822 cluster{CLUSTER} standalone Gram/T32 exact31 parent",
        "snapshot_sha256": base.EXPECTED_HASH,
        "environment_start": env_start,
        "candidate": {
            "cluster_size": CLUSTER,
            "threads_per_cta": 512,
            "shared_bytes_per_cta": standalone.SHARED_BYTES,
            "component_evidence": "results/e822_standalone_cluster_gram_t32.json",
        },
        "correctness": correctness,
        "parent_paired": timing,
        "rotations": rotations,
        "decision": (
            "GO_PARENT_AND_ROTATIONS"
            if timing is not None and timing["paired_saving_median_ms"] > 0
            and len(rotations) == len(ROTATIONS)
            else "NO_GO_CORRECTNESS_OR_PARENT"
        ),
        "environment_finish": base.environment("parent_finish"),
        "submission_sha256_at_finish": base.assert_hash("parent_finish"),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    LOG.write_text(
        f"correctness={correctness}\ntiming={timing}\nrotations={rotations}\n"
    )
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
