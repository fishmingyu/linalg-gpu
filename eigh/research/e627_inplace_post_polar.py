"""Fuse post-replay Newton polar pointwise work into the Gram matrix."""

from __future__ import annotations

import contextlib
import hashlib
from pathlib import Path
import statistics

import torch

import submission as sub
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.bw483_tridiag40_split4_audit import exact_mask
from research.e623_mixed1024_polar_schedule import candidate as staged_candidate
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
EXPECTED_HASH = "b1430d2f008f87e4001a207d3de4674ab648c4580322708f0cb6e62a735900fb"
ORIGINAL = sub._e549_owned_exact1024


@torch.no_grad()
def candidate(matrix: torch.Tensor):
    # Reuse the audited data path but replace matmul through a local helper by
    # spelling out the current owned route with an in-place polar schedule.
    native_band = sub._e549_native_band32_mask(matrix)
    dense_mask = ~native_band
    dense_input = matrix[dense_mask].contiguous()
    band_input = matrix[native_band].contiguous()
    if dense_input.shape[0]:
        reduced, panels = sub.dense_to_band32(
            dense_input, precision="tf32", save_panels=True
        )
    else:
        reduced, panels = dense_input, []
    band = torch.cat((reduced, band_input), dim=0)
    dense_count = dense_input.shape[0]
    tridiagonal, reflectors = sub._e549_band32_to_tridiagonal_n1024(band)
    vectors, values = sub._e549_tridiag_solve1024(tridiagonal)
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("high")
    vectors = sub._e549_sparse_wy1024_replay(vectors, reflectors)
    for _ in range(2):
        gram = vectors.mT @ vectors
        gram.mul_(-0.5)
        gram.diagonal(dim1=-2, dim2=-1).add_(1.5)
        vectors = vectors @ gram
    torch.set_float32_matmul_precision(previous)
    dense_vectors = sub.dense_panel_backtransform(
        vectors[:dense_count].contiguous(), panels, precision="highest"
    ) if dense_count else vectors[:0]
    output_vectors = torch.empty_like(matrix)
    output_values = torch.empty(matrix.shape[:-1], device=matrix.device)
    output_vectors[dense_mask] = dense_vectors
    output_values[dense_mask] = values[:dense_count]
    output_vectors[native_band] = vectors[dense_count:]
    output_values[native_band] = values[dense_count:]
    return output_vectors, output_values


@contextlib.contextmanager
def patched(enabled: bool):
    sub._e549_owned_exact1024 = candidate if enabled else ORIGINAL
    try:
        yield
    finally:
        sub._e549_owned_exact1024 = ORIGINAL


def run(data: torch.Tensor, enabled: bool, exact_only: bool):
    with patched(enabled):
        return (
            sub._e549_owned_exact1024(data)
            if exact_only else sub.custom_kernel(data)
        )


def paired(data: torch.Tensor, exact_only: bool, pairs=24):
    run(data, False, exact_only); run(data, True, exact_only)
    torch.cuda.synchronize()
    old, new, savings = [], [], []
    for pair in range(pairs):
        for enabled in ((False, True) if pair % 2 == 0 else (True, False)):
            clear_l2_cache()
            begin, end = torch.cuda.Event(True), torch.cuda.Event(True)
            begin.record(); output = run(data, enabled, exact_only)
            end.record(); end.synchronize()
            value = begin.elapsed_time(end)
            (new if enabled else old).append(value)
            if enabled:
                candidate_value = value
            else:
                production_value = value
            del output
        savings.append(production_value - candidate_value)
    return {
        "production": statistics.median(old),
        "candidate": statistics.median(new),
        "saving": statistics.median(savings),
        "wins": sum(value > 0 for value in savings),
        "old": old, "new": new,
    }


@torch.no_grad()
def main():
    digest = hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()
    if digest != EXPECTED_HASH:
        raise RuntimeError(f"source drift: {digest}")
    data = generate_input(60, 1024, 2, benchmark_input_seed(770002), "mixed")
    exact = data[exact_mask(data)].contiguous()
    output = candidate(exact)
    print(f"actual_check={check_implementation(exact, output)}", flush=True)
    print(f"exact_paired={paired(exact, True)}", flush=True)
    for global_seed in (17, 5907, 99173, 20260703):
        declared = _combine(770002, global_seed)
        rotated = generate_input(
            60, 1024, 2, benchmark_input_seed(declared), "mixed"
        )
        print(
            f"rotation={global_seed} "
            f"check={check_implementation(rotated, run(rotated, True, False))}",
            flush=True,
        )
    print(f"parent_paired={paired(data, False)}", flush=True)


if __name__ == "__main__":
    main()
