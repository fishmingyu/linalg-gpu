"""E1668: replace E1661 prefix atomic/poll with a two-warp named barrier."""

from __future__ import annotations

from contextlib import contextmanager
import functools
import json

import torch

import submission as sub
from reference import check_implementation
from research import e1659_b32_main_dependency_clock as assets
from research.e1661_b32_prefix_producer_overlap import difference
from research.e1663_b32_rank0_preupdate import (
    EXPECTED,
    ORIGINAL,
    ROTATIONS,
    ROOT,
    digest,
    matrix_for,
    paired,
    storage,
)


OUTPUT = ROOT / "results/e1668_b32_prefix_two_warp_barrier.json"
MAIN_NAME = "e1668_b32_lower_main_prefix_bar64"
TAIL_NAME = "e1668_b32_tail_prefix_bar64"


def candidate_source(source, old_name, new_name):
    source = source.replace(old_name, new_name, 1)
    declaration = "    __shared__ volatile int prefix_ready;\n"
    initialize = "    if (tid == 0) prefix_ready = 0;\n"
    publish = r'''            if (rank == 0 && lane == 0) {
                __threadfence_block();
                atomicExch((int*)&prefix_ready, epoch + 1);
            }
'''
    wait = r'''            if (lane == 0) {
                while (atomicAdd((int*)&prefix_ready, 0) < epoch + 1)
                    __nanosleep(64);
            }
            __syncwarp();
'''
    if source.count(declaration) != 1 or source.count(initialize) != 1:
        raise RuntimeError("E1668 prefix state anchor changed")
    if source.count(publish) != 2 or source.count(wait) != 2:
        raise RuntimeError("E1668 prefix protocol anchor changed")
    source = source.replace(declaration, "", 1).replace(initialize, "", 1)
    source = source.replace(publish, "").replace(wait, "")
    prefix = "        // Prefix update overlaps the downstream reflector producer.\n"
    barrier = '''        if (rank == 0 && (warp == 0 || warp == 16))
            asm volatile("bar.sync 3, 64;" ::: "memory");
'''
    if source.count(prefix) != 2:
        raise RuntimeError("E1668 prefix insertion anchor changed")
    return source.replace(prefix, barrier + prefix)


@functools.cache
def main_kernel():
    source = candidate_source(
        sub._e1208_b32_main_source(), sub._E1208_B32_MAIN_NAME, MAIN_NAME
    )
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source, MAIN_NAME), MAIN_NAME)


@functools.cache
def tail_kernel():
    source = candidate_source(
        sub._e1208_b32_tail_source(), sub._E1208_B32_TAIL_NAME, TAIL_NAME
    )
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source, TAIL_NAME), TAIL_NAME)


@torch.no_grad()
def chase(matrix, candidate):
    output = matrix
    reflectors = storage(matrix)
    (main_kernel() if candidate else sub._e1208_b32_main_kernel()).launch(
        (matrix.shape[0] * 4, 1, 1), (1024, 1, 1), (output, reflectors)
    )
    tiles = (1024 - sub._E1208_B32_BOUNDARY + 31) // 32
    sub._e1208_b32_mirror_kernel().launch(
        (matrix.shape[0], tiles, tiles),
        (32, 8, 1),
        (output, matrix.shape[0]),
    )
    (tail_kernel() if candidate else sub._e1208_b32_tail_kernel()).launch(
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
    band = assets.common_band()
    reference = chase(band.clone(), False)
    trial = chase(band.clone(), True)
    torch.cuda.synchronize()
    equality = difference(reference, trial)
    stage = checker = parent_ab = None
    rotations = []
    if equality["matrix_bitwise"] and equality["reflectors_bitwise"]:
        stage = paired(
            lambda: chase(band.clone(), False),
            lambda: chase(band.clone(), True),
        )
        if stage["paired_saving_median_ms"] >= 0.04:
            data = matrix_for()
            output = parent(data, True)
            checker = list(check_implementation(data, output))
            if checker[0]:
                parent_ab = paired(
                    lambda: parent(data, False),
                    lambda: parent(data, True),
                )
                for rotation in ROTATIONS:
                    rotated = matrix_for(rotation)
                    rotations.append(
                        {
                            "rotation": rotation,
                            "checker": list(
                                check_implementation(
                                    rotated, parent(rotated, True)
                                )
                            ),
                        }
                    )
    result = {
        "experiment": "E1668 B32 prefix two-warp barrier",
        "submission_sha256": digest(),
        "default_queue_only": True,
        "equality": equality,
        "stage_ab": stage,
        "parent_checker": checker,
        "parent_ab": parent_ab,
        "rotations": rotations,
        "decision": (
            "CONTINUE"
            if parent_ab is not None
            and parent_ab["paired_saving_median_ms"] >= 0.04
            and len(rotations) == len(ROTATIONS)
            and all(row["checker"][0] for row in rotations)
            else "NO_GO"
        ),
        "submission_sha256_at_finish": digest(),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
