"""E1685: let the dedicated producer CTA consume the final scalar block."""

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
EXPECTED = "48ef40fc41ee5eb8101c4b693cc079a0bb7bb7e6770a0a0295e1145aedfa6198"
OUTPUT = ROOT / "results/e1685_b32_rank0_final_block.json"
NAME = "e1685_b32_lower_main_rank0_final"
ORIGINAL = sub._e549_band32_to_tridiagonal_n1024


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def candidate_source():
    source = sub._e1208_b32_main_source().replace(
        sub._E1208_B32_MAIN_NAME, NAME, 1
    )
    old = '''            if (diamond_second) {
                active = false;
                quad = false;
                pair = false;
                strided = false;
                if (rank > 0) {
                    const int full_quads = (block_count - 1) >> 2;
                    const int quad_phases = (full_quads + 2) / 3;
                    const int group = phase * 3 + rank - 1;
                    if (phase < quad_phases && group < full_quads) {
                        active = true;
                        quad = true;
                        block_base = group << 2;
                    } else if (phase >= quad_phases) {
                        const int item = (phase - quad_phases) * 3 + rank - 1;
                        const int remainder = block_count - (full_quads << 2);
                        active = item < remainder;
                        block_base = (full_quads << 2) + item;
                    }
                }
            }'''
    new = '''            if (diamond_second) {
                active = false;
                quad = false;
                pair = false;
                strided = false;
                const int full_quads = (block_count - 1) >> 2;
                const int quad_phases = (full_quads + 2) / 3;
                const int remainder = block_count - (full_quads << 2);
                const int group = phase * 3 + rank - 1;
                if (rank > 0 && phase < quad_phases && group < full_quads) {
                    active = true;
                    quad = true;
                    block_base = group << 2;
                } else if (rank > 0 && phase == quad_phases) {
                    const int item = rank - 1;
                    active = item < remainder - 1;
                    block_base = (full_quads << 2) + item;
                } else if (rank == 0 && phase == quad_phases
                           && remainder > 0) {
                    active = true;
                    block_base = (full_quads << 2) + remainder - 1;
                }
            }'''
    if source.count(old) != 1:
        raise RuntimeError(f"E1685 schedule anchor changed: {source.count(old)}")
    return source.replace(old, new, 1)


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
        "experiment": "E1685 B32 rank0 final block",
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
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
