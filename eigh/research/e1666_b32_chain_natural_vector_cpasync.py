"""E1666: vectorize only naturally aligned B32 chain columns.

Columns with start mod 4 == 0 use 16-byte copies; mod 4 == 2 use 8-byte
copies; odd columns retain the exact scalar path.  This avoids E1665's padded
layout and per-lane head/body/tail address construction.
"""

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
from research.e1665_b32_chain_vector_cpasync import INITIAL_LOAD, NEXT_LOAD


OUTPUT = ROOT / "results/e1666_b32_chain_natural_vector_cpasync.json"
MAIN_NAME = "e1666_b32_lower_main_chain_natural_vector_copy"


INITIAL_NATURAL = r'''            {
                const int load_row = (warp << 1) + (lane >> 4);
                const int item = lane & 15;
                const int alignment = first_support & 3;
                if (alignment == 0) {
                    if (load_row < length && item < 8) {
                        const int load_col = item << 2;
                        const int dst = __cvta_generic_to_shared(
                            &chain_tile[1][load_row][load_col]);
                        const float* src = matrices + matrix_base
                            + (long long)(support_start + load_row) * n
                            + first_support + load_col;
                        asm volatile(
                            "cp.async.ca.shared.global [%0], [%1], 16;"
                            :: "r"(dst), "l"(src));
                    }
                } else if (alignment == 2) {
                    if (load_row < length) {
                        const int load_col = item << 1;
                        const int dst = __cvta_generic_to_shared(
                            &chain_tile[1][load_row][load_col]);
                        const float* src = matrices + matrix_base
                            + (long long)(support_start + load_row) * n
                            + first_support + load_col;
                        asm volatile(
                            "cp.async.ca.shared.global [%0], [%1], 8;"
                            :: "r"(dst), "l"(src));
                    }
                } else if (load_row < length) {
                    const int load_col = item;
                    const int dst0 = __cvta_generic_to_shared(
                        &chain_tile[1][load_row][load_col]);
                    const int dst1 = __cvta_generic_to_shared(
                        &chain_tile[1][load_row][load_col + 16]);
                    const float* src = matrices + matrix_base
                        + (long long)(support_start + load_row) * n
                        + first_support + load_col;
                    asm volatile(
                        "cp.async.ca.shared.global [%0], [%1], 4;"
                        :: "r"(dst0), "l"(src));
                    asm volatile(
                        "cp.async.ca.shared.global [%0], [%1], 4;"
                        :: "r"(dst1), "l"(src + 16));
                }
            }'''


NEXT_NATURAL = r'''                {
                    const int load_row = (warp << 1) + (lane >> 4);
                    const int item = lane & 15;
                    const int alignment = next_previous & 3;
                    if (alignment == 0) {
                        if (load_row < next_length && item < 8) {
                            const int load_col = item << 2;
                            const int dst = __cvta_generic_to_shared(
                                &chain_tile[(block + 1) & 1][load_row][load_col]);
                            const float* src = matrices + matrix_base
                                + (long long)(next_support + load_row) * n
                                + next_previous + load_col;
                            asm volatile(
                                "cp.async.ca.shared.global [%0], [%1], 16;"
                                :: "r"(dst), "l"(src));
                        }
                    } else if (alignment == 2) {
                        if (load_row < next_length) {
                            const int load_col = item << 1;
                            const int dst = __cvta_generic_to_shared(
                                &chain_tile[(block + 1) & 1][load_row][load_col]);
                            const float* src = matrices + matrix_base
                                + (long long)(next_support + load_row) * n
                                + next_previous + load_col;
                            asm volatile(
                                "cp.async.ca.shared.global [%0], [%1], 8;"
                                :: "r"(dst), "l"(src));
                        }
                    } else if (load_row < next_length) {
                        const int load_col = item;
                        const int dst0 = __cvta_generic_to_shared(
                            &chain_tile[(block + 1) & 1][load_row][load_col]);
                        const int dst1 = __cvta_generic_to_shared(
                            &chain_tile[(block + 1) & 1][load_row][load_col + 16]);
                        const float* src = matrices + matrix_base
                            + (long long)(next_support + load_row) * n
                            + next_previous + load_col;
                        asm volatile(
                            "cp.async.ca.shared.global [%0], [%1], 4;"
                            :: "r"(dst0), "l"(src));
                        asm volatile(
                            "cp.async.ca.shared.global [%0], [%1], 4;"
                            :: "r"(dst1), "l"(src + 16));
                    }
                }'''


def candidate_source(source):
    source = source.replace(sub._E1208_B32_MAIN_NAME, MAIN_NAME, 1)
    for old, new, expected, label in (
        (INITIAL_LOAD, INITIAL_NATURAL, 2, "initial"),
        (NEXT_LOAD, NEXT_NATURAL, 2, "next"),
    ):
        if source.count(old) != expected:
            raise RuntimeError(
                f"E1666 {label} anchor changed: {source.count(old)}"
            )
        source = source.replace(old, new)
    return source


@functools.cache
def main_kernel():
    source = candidate_source(sub._e1208_b32_main_source())
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source, MAIN_NAME), MAIN_NAME)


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
        "experiment": "E1666 B32 naturally aligned vector cp.async",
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
