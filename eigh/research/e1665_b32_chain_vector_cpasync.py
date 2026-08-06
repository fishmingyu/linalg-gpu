"""E1665: vectorize the B32 reflector-chain tile copies.

The current producer issues two scalar cp.async operations per lane for every
32x32 chain tile (1024 copy instructions).  The tile's global column is not
generally 16-byte aligned.  Pad each shared row to 36 floats, shift the logical
tile by the global column misalignment, and use scalar head/tail plus aligned
16-byte body copies.  The chain arithmetic and its reduction order are
unchanged.  Research only; bitwise equality gates timing.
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


OUTPUT = ROOT / "results/e1665_b32_chain_vector_cpasync.json"
MAIN_NAME = "e1665_b32_lower_main_chain_v4_copy"


INITIAL_LOAD = r'''            {
                const int load_row = (warp << 1) + (lane >> 4);
                const int load_col = lane & 15;
                if (load_row < length) {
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


INITIAL_V4 = r'''            {
                const int load_row = (warp << 1) + (lane >> 4);
                const int item = lane & 15;
                const int shift = first_support & 3;
                const int head = (4 - shift) & 3;
                const int body = (32 - head) >> 2;
                int logical = -1;
                int bytes = 4;
                if (item < head) {
                    logical = item;
                } else if (item < head + body) {
                    logical = head + ((item - head) << 2);
                    bytes = 16;
                } else if (item < head + body + shift) {
                    logical = head + (body << 2) + item - head - body;
                }
                if (load_row < length && logical >= 0) {
                    const int dst = __cvta_generic_to_shared(
                        &chain_tile[1][load_row][logical + shift]);
                    const float* src = matrices + matrix_base
                        + (long long)(support_start + load_row) * n
                        + first_support + logical;
                    if (bytes == 16)
                        asm volatile(
                            "cp.async.ca.shared.global [%0], [%1], 16;"
                            :: "r"(dst), "l"(src));
                    else
                        asm volatile(
                            "cp.async.ca.shared.global [%0], [%1], 4;"
                            :: "r"(dst), "l"(src));
                }
            }'''


NEXT_LOAD = r'''                {
                    const int load_row = (warp << 1) + (lane >> 4);
                    const int load_col = lane & 15;
                    if (load_row < next_length) {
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


NEXT_V4 = r'''                {
                    const int load_row = (warp << 1) + (lane >> 4);
                    const int item = lane & 15;
                    const int shift = next_previous & 3;
                    const int head = (4 - shift) & 3;
                    const int body = (32 - head) >> 2;
                    int logical = -1;
                    int bytes = 4;
                    if (item < head) {
                        logical = item;
                    } else if (item < head + body) {
                        logical = head + ((item - head) << 2);
                        bytes = 16;
                    } else if (item < head + body + shift) {
                        logical = head + (body << 2) + item - head - body;
                    }
                    if (load_row < next_length && logical >= 0) {
                        const int dst = __cvta_generic_to_shared(
                            &chain_tile[(block + 1) & 1][load_row]
                                [logical + shift]);
                        const float* src = matrices + matrix_base
                            + (long long)(next_support + load_row) * n
                            + next_previous + logical;
                        if (bytes == 16)
                            asm volatile(
                                "cp.async.ca.shared.global [%0], [%1], 16;"
                                :: "r"(dst), "l"(src));
                        else
                            asm volatile(
                                "cp.async.ca.shared.global [%0], [%1], 4;"
                                :: "r"(dst), "l"(src));
                    }
                }'''


COMPUTE_LOADS = r'''                    const float term0 = __fmul_rn(
                        chain_tile[block & 1][row][j0], h0);
                    const float term1 = __fmul_rn(
                        chain_tile[block & 1][row][j1], h1);'''


COMPUTE_V4 = r'''                    const int chain_shift = previous_start & 3;
                    const float term0 = __fmul_rn(
                        chain_tile[block & 1][row][j0 + chain_shift], h0);
                    const float term1 = __fmul_rn(
                        chain_tile[block & 1][row][j1 + chain_shift], h1);'''


def candidate_source(source):
    source = source.replace(sub._E1208_B32_MAIN_NAME, MAIN_NAME, 1)
    declaration = "    __shared__ float chain_tile[2][32][32];\n"
    if source.count(declaration) != 1:
        raise RuntimeError("E1665 chain shared declaration changed")
    source = source.replace(
        declaration, "    __shared__ float chain_tile[2][32][36];\n", 1
    )
    counts = (
        (INITIAL_LOAD, INITIAL_V4, 2, "initial"),
        (NEXT_LOAD, NEXT_V4, 2, "next"),
        (COMPUTE_LOADS, COMPUTE_V4, 2, "compute"),
    )
    for old, new, expected, label in counts:
        if source.count(old) != expected:
            raise RuntimeError(
                f"E1665 {label} anchor changed: {source.count(old)}"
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
        "experiment": "E1665 B32 chain aligned vector cp.async",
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
