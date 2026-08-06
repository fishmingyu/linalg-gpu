"""E1673: copy only the active 32-float B32 vector from producer DSM."""

from __future__ import annotations

from contextlib import contextmanager
import functools
import hashlib
import json
from pathlib import Path

import torch

import submission as sub
from reference import check_implementation
from research import e1670_b32_reader_scoped_acquire as base
from research.e1661_b32_prefix_producer_overlap import difference


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "fe669bf9d951518e6ced2bcac1f1cb4b5c15386ab98d597c1f421d58e440b6ec"
OUTPUT = ROOT / "results/e1673_b32_half_vector_dsm_copy.json"
NAME = "e1673_b32_lower_main_half_vector_dsm"
ORIGINAL = sub._e549_band32_to_tridiagonal_n1024


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def candidate_source():
    source = sub._e1208_b32_main_source().replace(
        sub._E1208_B32_MAIN_NAME, NAME, 1
    )
    fence = '''                if (local_warp < 2)
                    asm volatile("fence.acquire.cluster;" ::: "memory");'''
    fence_new = '''                if (local_warp == 0)
                    asm volatile("fence.acquire.cluster;" ::: "memory");'''
    copy = '''                for (int item = local_warp * 32 + lane;
                     item < storage_band;
                     item += local_warps * 32) {'''
    copy_new = '''                for (int item = local_warp * 32 + lane;
                     item < bandwidth;
                     item += local_warps * 32) {'''
    for old, new, label in ((fence, fence_new, "fence"), (copy, copy_new, "copy")):
        if source.count(old) != 1:
            raise RuntimeError(f"E1673 {label} anchor changed")
        source = source.replace(old, new, 1)
    return source


@functools.cache
def kernel():
    source = candidate_source()
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source, NAME), NAME)


@torch.no_grad()
def chase(matrix, candidate):
    output = matrix
    reflectors = base.storage(matrix)
    (kernel() if candidate else sub._e1208_b32_main_kernel()).launch(
        (matrix.shape[0] * 4, 1, 1), (1024, 1, 1), (output, reflectors)
    )
    tiles = (1024 - sub._E1208_B32_BOUNDARY + 31) // 32
    sub._e1208_b32_mirror_kernel().launch(
        (matrix.shape[0], tiles, tiles), (32, 8, 1), (output, matrix.shape[0])
    )
    sub._e1208_b32_tail_kernel().launch(
        (matrix.shape[0] * 4, 1, 1), (1024, 1, 1), (output, reflectors)
    )
    return output, reflectors


@contextmanager
def patched(candidate):
    sub._e549_band32_to_tridiagonal_n1024 = (
        (lambda matrix: chase(matrix, True)) if candidate else ORIGINAL
    )
    try:
        yield
    finally:
        sub._e549_band32_to_tridiagonal_n1024 = ORIGINAL


def parent(data, candidate):
    with patched(candidate):
        return sub.custom_kernel(data)


@torch.no_grad()
def main():
    if digest() != EXPECTED:
        raise RuntimeError(f"source drift: {digest()}")
    band = base.assets.common_band()
    reference = chase(band.clone(), False)
    trial = chase(band.clone(), True)
    torch.cuda.synchronize()
    equality = difference(reference, trial)
    stage = checker = parent_ab = None
    if equality["matrix_bitwise"] and equality["reflectors_bitwise"]:
        stage = base.paired(
            lambda: chase(band.clone(), False),
            lambda: chase(band.clone(), True),
        )
        if stage["paired_saving_median_ms"] >= 0.04:
            data = base.matrix_for()
            output = parent(data, True)
            checker = list(check_implementation(data, output))
            if checker[0]:
                parent_ab = base.paired(
                    lambda: parent(data, False),
                    lambda: parent(data, True),
                )
    result = {
        "experiment": "E1673 B32 half-vector DSM copy",
        "submission_sha256": digest(),
        "default_queue_only": True,
        "equality": equality,
        "stage_ab": stage,
        "parent_checker": checker,
        "parent_ab": parent_ab,
        "decision": (
            "CONTINUE"
            if parent_ab is not None
            and parent_ab["paired_saving_median_ms"] >= 0.04
            else "NO_GO"
        ),
        "submission_sha256_at_finish": digest(),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
