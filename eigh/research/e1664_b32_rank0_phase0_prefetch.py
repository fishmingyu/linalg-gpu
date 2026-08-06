"""E1664: prefetch rank0 phase-0 tiles under B32 reflector production.

E1663 proved that executing the complete updates in the spare half-CTA is
bitwise correct but competes with the producer.  This narrower candidate only
moves the existing global-to-shared copies for blocks 0 and 4.  The ordinary
phase-0 pair consumes the staged tiles and performs all arithmetic unchanged.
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


OUTPUT = ROOT / "results/e1664_b32_rank0_phase0_prefetch.json"
MAIN_NAME = "e1664_b32_lower_main_rank0_phase0_prefetch"


PREFETCH = r'''
        // E1664: stage the two tiles owned by rank0's phase-0 pair.  Reuse
        // the register-light half-CTA shape that compiled in E1663.
        if (diamond_second && diamond_first && rank == 0 && warp >= 16) {
            const int pre_warp = warp - 16;
            #pragma unroll
            for (int pre_group = 0; pre_group < 2; ++pre_group) {
                const int block = pre_group == 0 ? 0 : 4;
                if (pre_warp == 0 && lane == 0) {
                    while (atomicAdd((int*)&pre_ready[pre_group], 0)
                           < epoch + 1)
                        __nanosleep(64);
                }
                asm volatile("bar.sync 2, 512;" ::: "memory");
                const int support_start = first_support + block * bandwidth;
                const int next_start = support_start + bandwidth;
                #pragma unroll
                for (int q = 0; q < 2; ++q) {
                    const int row = pre_warp + q * 16;
                    const int diagonal_dst = __cvta_generic_to_shared(
                        &diagonal_tile[pre_group][row][lane]);
                    const int lower_dst = __cvta_generic_to_shared(
                        &lower_tile[pre_group][row][lane]);
                    const float* diagonal_src = matrices + matrix_base
                        + (long long)(support_start + row) * n
                        + support_start + lane;
                    const float* lower_src = matrices + matrix_base
                        + (long long)(next_start + row) * n
                        + support_start + lane;
                    asm volatile(
                        "cp.async.ca.shared.global [%0], [%1], 4;"
                        :: "r"(diagonal_dst), "l"(diagonal_src));
                    asm volatile(
                        "cp.async.ca.shared.global [%0], [%1], 4;"
                        :: "r"(lower_dst), "l"(lower_src));
                }
                asm volatile("cp.async.commit_group;");
                asm volatile("cp.async.wait_group 0;" ::: "memory");
                asm volatile("bar.sync 2, 512;" ::: "memory");
            }
        }
'''


def candidate_source(source):
    source = source.replace(sub._E1208_B32_MAIN_NAME, MAIN_NAME, 1)
    ready = "    __shared__ volatile int prefix_ready;\n"
    initialize = "    if (tid == 0) prefix_ready = 0;\n"
    if source.count(ready) != 1 or source.count(initialize) != 1:
        raise RuntimeError("E1664 readiness anchor changed")
    source = source.replace(
        ready, ready + "    __shared__ volatile int pre_ready[2];\n", 1
    ).replace(
        initialize, initialize + "    if (tid < 2) pre_ready[tid] = 0;\n", 1
    )

    chain = "        // The first column of H_k is all that is needed to create the next\n"
    if source.count(chain) != 2:
        raise RuntimeError("E1664 chain insertion anchor changed")
    source = source.replace(chain, PREFETCH + chain)

    publish_anchor = r'''                chain_h[i0] = (i0 == 0 ? 1.0f : 0.0f)
                    - 2.0f * x0 * h_v0;'''
    publish = publish_anchor + r'''
                if (rank == 0 && lane == 0
                    && (block == 1 || block == 5)) {
                    __threadfence_block();
                    atomicExch((int*)&pre_ready[block == 1 ? 0 : 1],
                               epoch + 1);
                }'''
    if source.count(publish_anchor) != 2:
        raise RuntimeError("E1664 reflector publication anchor changed")
    source = source.replace(publish_anchor, publish)

    length_anchor = '''            const int length = min(bandwidth, n - support_start);

            {
                #pragma unroll
'''
    length_new = '''            const int length = min(bandwidth, n - support_start);

            if (!(diamond_second && diamond_first
                  && rank == 0 && phase == 0)) {
                #pragma unroll
'''
    if source.count(length_anchor) != 1:
        raise RuntimeError("E1664 phase load start changed")
    source = source.replace(length_anchor, length_new, 1)

    cross_comment = '''            // The neighboring cross tile is independent of the diagonal
            // update.  Launch its copies now and consume them only after the
            // diagonal math, hiding their long-scoreboard latency.
            if (block + 1 < block_count) {'''
    cross_guard = cross_comment.replace(
        "if (block + 1 < block_count)",
        "if (!(diamond_second && diamond_first && rank == 0 && phase == 0)"
        " && block + 1 < block_count)",
    )
    if source.count(cross_comment) != 1:
        raise RuntimeError("E1664 cross load guard changed")
    source = source.replace(cross_comment, cross_guard, 1)

    wait_end = '''            if (block + 1 < block_count) {
                asm volatile("cp.async.wait_group 1;" ::: "memory");
            } else {
                asm volatile("cp.async.wait_group 0;" ::: "memory");
            }
            __syncthreads();

            // Diagonal tile H_k A_kk H_k.'''
    wait_new = '''            if (!(diamond_second && diamond_first
                  && rank == 0 && phase == 0)) {
                if (block + 1 < block_count) {
                    asm volatile("cp.async.wait_group 1;" ::: "memory");
                } else {
                    asm volatile("cp.async.wait_group 0;" ::: "memory");
                }
            }
            __syncthreads();

            // Diagonal tile H_k A_kk H_k.'''
    if source.count(wait_end) != 1:
        raise RuntimeError("E1664 phase load end changed")
    return source.replace(wait_end, wait_new, 1)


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
        "experiment": "E1664 B32 rank0 phase-0 tile prefetch",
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
