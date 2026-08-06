"""Search pre/post polar schedules around the low-precision B32 replay."""

from __future__ import annotations

import hashlib
from pathlib import Path
import statistics
import contextlib

import torch

import submission as sub
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.bw483_tridiag40_split4_audit import exact_mask
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
EXPECTED_HASH = "8f2427f318417db4eb3405983d41d7ec55e837921c57c9ee1c13a56eb470d2a4"
ORIGINAL_EXACT = sub._e549_owned_exact1024


@torch.no_grad()
def candidate(matrix: torch.Tensor, pre: int, post: int):
    native_band = sub._e549_native_band32_mask(matrix)
    dense_mask = ~native_band
    if not bool(native_band.any()):
        band, panels = sub.dense_to_band32(
            matrix, precision="tf32", save_panels=True
        )
        dense_count = matrix.shape[0]
    else:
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
    identity = torch.eye(1024, device=matrix.device).expand(
        matrix.shape[0], -1, -1
    )
    for _ in range(pre):
        vectors = 0.5 * vectors @ (3.0 * identity - vectors.mT @ vectors)
    vectors = sub._e549_sparse_wy1024_replay(vectors, reflectors)
    for _ in range(post):
        vectors = 0.5 * vectors @ (3.0 * identity - vectors.mT @ vectors)
    torch.set_float32_matmul_precision(previous)
    dense_vectors = sub.dense_panel_backtransform(
        vectors[:dense_count].contiguous(), panels, precision="highest"
    ) if dense_count else vectors[:0]
    if not bool(native_band.any()):
        return dense_vectors, values
    output_vectors = torch.empty_like(matrix)
    output_values = torch.empty(matrix.shape[:-1], device=matrix.device)
    output_vectors[dense_mask] = dense_vectors
    output_values[dense_mask] = values[:dense_count]
    output_vectors[native_band] = vectors[dense_count:]
    output_values[native_band] = values[dense_count:]
    return output_vectors, output_values


def timed(function, repeats=8):
    function()
    torch.cuda.synchronize()
    samples = []
    for _ in range(repeats):
        begin, end = torch.cuda.Event(True), torch.cuda.Event(True)
        begin.record()
        output = function()
        end.record()
        end.synchronize()
        samples.append(begin.elapsed_time(end))
        del output
    return statistics.median(samples), samples


@contextlib.contextmanager
def patched_exact(enabled: bool):
    sub._e549_owned_exact1024 = (
        (lambda matrix: candidate(matrix, 0, 2)) if enabled else ORIGINAL_EXACT
    )
    try:
        yield
    finally:
        sub._e549_owned_exact1024 = ORIGINAL_EXACT


def parent(data: torch.Tensor, enabled: bool):
    with patched_exact(enabled):
        return sub.custom_kernel(data)


def paired_parent(data: torch.Tensor, pairs=24):
    parent(data, False)
    parent(data, True)
    torch.cuda.synchronize()
    old, new, savings = [], [], []
    for pair in range(pairs):
        order = (False, True) if pair % 2 == 0 else (True, False)
        local = {}
        for enabled in order:
            clear_l2_cache()
            begin, end = torch.cuda.Event(True), torch.cuda.Event(True)
            begin.record()
            output = parent(data, enabled)
            end.record()
            end.synchronize()
            value = begin.elapsed_time(end)
            (new if enabled else old).append(value)
            local[enabled] = value
            del output
        savings.append(local[False] - local[True])
    return {
        "production": statistics.median(old),
        "candidate": statistics.median(new),
        "paired_saving": statistics.median(savings),
        "candidate_faster": sum(value > 0 for value in savings),
        "production_samples": old,
        "candidate_samples": new,
    }


@torch.no_grad()
def main():
    digest = hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()
    if digest != EXPECTED_HASH:
        raise RuntimeError(f"source drift: {digest}")
    actual = generate_input(
        60, 1024, 2, benchmark_input_seed(770002), "mixed"
    )
    exact = actual[exact_mask(actual)].contiguous()
    passing = []
    for schedule in ((2, 2), (1, 2), (0, 2), (1, 1), (0, 3)):
        pre, post = schedule
        median, samples = timed(lambda: candidate(exact, pre, post))
        output = candidate(exact, pre, post)
        check = check_implementation(exact, output)
        print(
            f"pre={pre} post={post} median={median:.6f} "
            f"samples={samples} check={check}", flush=True
        )
        if check[0]:
            passing.append(schedule)
    for pre, post in passing:
        if pre + post >= 4:
            continue
        all_good = True
        for global_seed in (17, 5907, 99173, 20260703):
            declared = _combine(770002, global_seed)
            data = generate_input(
                60, 1024, 2, benchmark_input_seed(declared), "mixed"
            )
            local = data[exact_mask(data)].contiguous()
            check = check_implementation(local, candidate(local, pre, post))
            all_good &= bool(check[0])
            print(
                f"schedule=({pre},{post}) rotation={global_seed} check={check}",
                flush=True,
            )
        print(f"schedule=({pre},{post}) rotations_good={all_good}", flush=True)
    for global_seed in (17, 5907, 99173, 20260703):
        declared = _combine(770002, global_seed)
        data = generate_input(
            60, 1024, 2, benchmark_input_seed(declared), "mixed"
        )
        output = parent(data, True)
        print(
            f"parent_rotation={global_seed} "
            f"check={check_implementation(data, output)}", flush=True
        )
    print(f"parent_paired={paired_parent(actual)}", flush=True)


if __name__ == "__main__":
    main()
