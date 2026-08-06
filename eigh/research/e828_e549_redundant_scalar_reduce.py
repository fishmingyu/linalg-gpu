"""E828: trade two CTA barriers per tile for redundant warp reductions.

Every local warp needs the same 32-term diagonal/cross scalar.  Production
has local warp 0 compute it, publish it through shared memory, then executes
a CTA barrier.  Once the projection vectors are ready, every warp can compute
the identical scalar independently with one warp reduction.  This removes
two CTA barriers per normal tile without changing arithmetic order.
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
from research.benchmark_inputs import benchmark_input_seed
from research import b200_band32_safe_quad as quad
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
EXPECTED_HASH = "504cd8ce463dc221440f521fd96da83f05715e42c236615fe0e5512248796841"
OUTPUT = ROOT / "results/e828_e549_redundant_scalar_reduce.json"
NAME = "e828b_e549_redundant_scalar_reduce"
ORIGINAL = sub._e549_band32_to_tridiagonal_n1024


def source_hash():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def replace_once(source, old, new):
    if source.count(old) != 1:
        raise RuntimeError(f"anchor count {source.count(old)} for {old[:100]!r}")
    return source.replace(old, new, 1)


def candidate_source():
    source = quad.safe_source(NAME, quad=True)
    old = """            if (local_warp == 0) {
                float projection = 0.0f;
                if (lane < length) {
                    projection += vectors[block][lane]
                        * right_projection[subgroup][lane];
                }
                if (lane + 32 < length) {
                    projection += vectors[block][lane + 32]
                        * right_projection[subgroup][lane + 32];
                }
                projection = warp_sum(projection);
                if (lane == 0) scalar[subgroup] = projection;
            }
            __syncthreads();
            const float diagonal_scalar = scalar[subgroup];"""
    new = """            float diagonal_scalar = 0.0f;
            if (lane < length) {
                diagonal_scalar += vectors[block][lane]
                    * right_projection[subgroup][lane];
            }
            if (lane + 32 < length) {
                diagonal_scalar += vectors[block][lane + 32]
                    * right_projection[subgroup][lane + 32];
            }
            diagonal_scalar = __shfl_sync(
                0xffffffffu, warp_sum(diagonal_scalar), 0);"""
    source = replace_once(source, old, new)

    old = """            if (local_warp == 0) {
                float cross = 0.0f;
                if (lane < length) {
                    cross += vectors[block][lane] * right_projection[subgroup][lane];
                }
                if (lane + 32 < length) {
                    cross += vectors[block][lane + 32]
                        * right_projection[subgroup][lane + 32];
                }
                cross = warp_sum(cross);
                if (lane == 0) scalar[subgroup] = cross;
            }
            __syncthreads();
            const float cross_scalar = scalar[subgroup];"""
    new = """            float cross_scalar = 0.0f;
            if (lane < length) {
                cross_scalar += vectors[block][lane]
                    * right_projection[subgroup][lane];
            }
            if (lane + 32 < length) {
                cross_scalar += vectors[block][lane + 32]
                    * right_projection[subgroup][lane + 32];
            }
            cross_scalar = __shfl_sync(
                0xffffffffu, warp_sum(cross_scalar), 0);"""
    source = replace_once(source, old, new)
    return source


_KERNEL = None


def kernel():
    global _KERNEL
    if _KERNEL is None:
        _KERNEL = sub.CUDAKernel(sub._fast_nvrtc_compile(candidate_source(), NAME), NAME)
    return _KERNEL


@torch.no_grad()
def chase(matrix):
    output = matrix.clone()
    reflectors = torch.empty((matrix.shape[0], 1024, 32, 64), device=matrix.device, dtype=torch.float32)
    kernel().launch((matrix.shape[0] * 4, 1, 1), (1024, 1, 1), (output, reflectors))
    return output, reflectors


@contextlib.contextmanager
def patched(candidate):
    sub._e549_band32_to_tridiagonal_n1024 = chase if candidate else ORIGINAL
    try:
        yield
    finally:
        sub._e549_band32_to_tridiagonal_n1024 = ORIGINAL


def matrix_for(rotation=None):
    declared = 770002 if rotation is None else _combine(770002, rotation)
    return generate_input(60, 1024, 2, benchmark_input_seed(declared), "mixed")


@torch.no_grad()
def parent(matrix, candidate):
    with patched(candidate):
        return sub.custom_kernel(matrix)


@torch.no_grad()
def common_band(matrix):
    exact = matrix[quad.exact_mask(matrix)].contiguous()
    return quad.common_band(exact)[0]


def elapsed(function):
    clear_l2_cache(); begin, end = torch.cuda.Event(True), torch.cuda.Event(True)
    begin.record(); output = function(); end.record(); end.synchronize()
    value = float(begin.elapsed_time(end)); del output
    return value


def paired(old, new, pairs):
    old(); new(); new(); old(); a, b, savings = [], [], []
    for index in range(pairs):
        order = ((False, old), (True, new)) if not index & 1 else ((True, new), (False, old))
        row = {}
        for label, function in order:
            row[label] = elapsed(function)
        a.append(row[False]); b.append(row[True]); savings.append(row[False] - row[True])
    return {"old_median_ms": statistics.median(a), "new_median_ms": statistics.median(b),
            "paired_saving_median_ms": statistics.median(savings),
            "new_wins": sum(value > 0 for value in savings),
            "old_samples_ms": a, "new_samples_ms": b, "paired_savings_ms": savings}


@torch.no_grad()
def main():
    if source_hash() != EXPECTED_HASH:
        raise RuntimeError(source_hash())
    if int(torch.cuda.current_stream().cuda_stream) != int(torch.cuda.default_stream().cuda_stream):
        raise RuntimeError("default stream required")
    matrix = matrix_for(); band = common_band(matrix)
    old, new = ORIGINAL(band), chase(band)
    equality = {"tridiagonal_bitwise": bool(torch.equal(old[0], new[0])),
                "reflectors_bitwise": bool(torch.equal(old[1], new[1])),
                "tridiagonal_max_abs": float((old[0] - new[0]).abs().amax().item()),
                "reflectors_max_abs": float((old[1] - new[1]).abs().amax().item())}
    stage = paired(lambda: ORIGINAL(band), lambda: chase(band), 24)
    checker = list(check_implementation(matrix, parent(matrix, True)))
    parent_timing = paired(lambda: parent(matrix, False), lambda: parent(matrix, True), 24) if checker[0] and stage["paired_saving_median_ms"] >= 0.15 else None
    rotations = []
    if parent_timing is not None and parent_timing["paired_saving_median_ms"] >= 0.15:
        for rotation in (17, 5907,99173,20260703,271828,314159):
            local = matrix_for(rotation); local_checker = list(check_implementation(local, parent(local, True)))
            rotations.append({"rotation": rotation, "checker": local_checker}); print(rotation, local_checker, flush=True)
            if not local_checker[0]: break
    result = {"experiment": "E828 E549 redundant scalar reduction", "submission_sha256": EXPECTED_HASH,
              "equality": equality, "stage": stage, "checker": checker, "parent": parent_timing,
              "rotations": rotations, "submission_sha256_at_finish": source_hash(), "submission_modified": False}
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n"); print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
