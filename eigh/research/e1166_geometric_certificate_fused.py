"""E1166: reuse the two-tile supplied-scale certificate for geometric1024."""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import statistics

import torch

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "72ae322723c9ae197c4e3294f682c24814b89517697ed43d169ab3e851692293"
OUTPUT = ROOT / "results/e1166_geometric_certificate_fused.json"
ORIGINAL = sub._certify_geometric_output


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


@torch.no_grad()
def candidate(data, vectors, values, matrix_scale=None):
    batch, n, _ = data.shape
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    try:
        offsets = torch.arange(-3, 3, device=data.device)[None, :]
        negative_end = (values < 0.0).sum(dim=1)
        positive_begin = (values <= 0.0).sum(dim=1)
        indices = torch.cat(
            (
                negative_end[:, None] + offsets,
                positive_begin[:, None] + offsets,
            ),
            dim=1,
        ).clamp(0, n - 1)
        ratio = (2.0 * torch.finfo(torch.float32).eps) ** (
            1.0 / float(n - 1)
        )
        nonzero_count = (values != 0.0).sum(dim=1)
        magnitude_threshold = values.abs().amax(dim=1) * ratio ** (
            0.5 * nonzero_count.to(torch.float32) - 0.5
        )
        magnitude_gap = (values.abs() - magnitude_threshold[:, None]).abs()
        magnitude_indices = magnitude_gap.topk(
            4, dim=1, largest=False
        ).indices
        indices = torch.cat((indices, magnitude_indices), dim=1)
        selected_vectors = vectors.gather(
            2, indices[:, None, :].expand(-1, n, -1)
        )
        selected_values = values.gather(1, indices)
        products = data @ selected_vectors
        gram = selected_vectors.mT @ selected_vectors
        if matrix_scale is None:
            matrix_scale = data.abs().sum(dim=1).amax(dim=1)
        workspace = torch.empty(
            (batch, 4, n), device=data.device, dtype=torch.float32
        )
        safe = torch.empty((batch,), device=data.device, dtype=torch.bool)
        scores = torch.empty((batch, 4), device=data.device)
        sub._e668_certificate_partial_reduction_kernel[(batch, 2)](
            data,
            selected_vectors,
            selected_values,
            products,
            gram,
            values,
            workspace,
            selected_count=16,
            n=1024,
            block_cols=8,
            supplied_scale=True,
            num_warps=8,
            num_stages=1,
        )
        eps = torch.finfo(torch.float32).eps
        sub._e668_certificate_final_reduction_kernel[(batch,)](
            workspace,
            values,
            matrix_scale,
            safe,
            scores,
            matrix_scale_stride=matrix_scale.stride(0),
            supplied_scale=True,
            eigen_limit=0.975 * 200.0 * 1024.0 * eps,
            ordering_limit=0.975 * 100.0 * 1024.0 * eps,
            n=1024,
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


@contextmanager
def enabled(value):
    sub._certify_geometric_output = candidate if value else ORIGINAL
    try:
        yield
    finally:
        sub._certify_geometric_output = ORIGINAL


@torch.no_grad()
def parent(data, value):
    with enabled(value):
        return sub.custom_kernel(data)


def elapsed(data, value):
    clear_l2_cache()
    begin, end = torch.cuda.Event(True), torch.cuda.Event(True)
    begin.record()
    output = parent(data, value)
    end.record()
    end.synchronize()
    result = float(begin.elapsed_time(end))
    del output
    return result


def paired(data, pairs=32):
    for value in (False, True, True, False):
        output = parent(data, value)
        del output
    torch.cuda.synchronize()
    base, trial, savings = [], [], []
    for index in range(pairs):
        order = (False, True) if not index & 1 else (True, False)
        row = {value: elapsed(data, value) for value in order}
        base.append(row[False])
        trial.append(row[True])
        savings.append(row[False] - row[True])
    return {
        "baseline_median_ms": statistics.median(base),
        "candidate_median_ms": statistics.median(trial),
        "paired_saving_median_ms": statistics.median(savings),
        "wins": sum(value > 0 for value in savings),
        "pairs": pairs,
    }


@torch.no_grad()
def main():
    if digest() != EXPECTED:
        raise RuntimeError(digest())
    data = generate_input(
        60,
        1024,
        0,
        benchmark_input_seed(780007),
        "lapack_dense_geometric_spectrum",
    )
    baseline = parent(data, False)
    trial = parent(data, True)
    equality = {
        "vectors": bool(torch.equal(baseline[0], trial[0])),
        "values": bool(torch.equal(baseline[1], trial[1])),
    }
    checker = list(check_implementation(data, trial))
    del baseline, trial
    result = {
        "experiment": "E1166 geometric1024 fused certificate",
        "submission_sha256": EXPECTED,
        "output_bitwise": equality,
        "checker": checker,
        "parent_timing": paired(data),
        "submission_sha256_at_finish": digest(),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
