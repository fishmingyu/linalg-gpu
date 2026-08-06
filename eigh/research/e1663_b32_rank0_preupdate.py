"""E1663: hide rank0's main phase-0 blocks under reflector production.

For every diamond column after the first, rank0 warps 0--15 construct the
spatial reflector chain.  Production leaves warps 16--31 idle after E1661's
prefix update.  Once v1 and v5 are published, those warps can apply the exact
existing lower-authoritative updates for blocks 0 and 4.  These are precisely
the two blocks rank0 owns in the normal phase-0 pair, so that pair is removed
after the producer/consumer rendezvous.  No reduction order is changed.

Research only: bitwise equality is required before any timing or parent test.
"""

from __future__ import annotations

from contextlib import contextmanager
from eval import _combine
import functools
import hashlib
import json
from pathlib import Path
import statistics
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research import e1659_b32_main_dependency_clock as assets
from research.e1661_b32_prefix_producer_overlap import difference
from utils import clear_l2_cache


EXPECTED = "1bb186971f687985f545e0078694831070be9fbb4cd6937d7cbcf45d0d2c23e0"
OUTPUT = ROOT / "results/e1663_b32_rank0_preupdate.json"
MAIN_NAME = "e1663_b32_lower_main_rank0_preupdate"
ORIGINAL = sub._e549_band32_to_tridiagonal_n1024
ROTATIONS = (17, 5907, 99173, 20260703)


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


PREUPDATE = r'''
        // E1663: rank0's spare half-CTA consumes the two blocks that it
        // otherwise owns in phase 0.  v_{block+1} is the last input needed.
        if (diamond_second && diamond_first && rank == 0 && warp >= 16) {
            const int pre_warp = warp - 16;
            #pragma unroll
            for (int pre_item = 0; pre_item < 2; ++pre_item) {
                const int block = pre_item == 0 ? 0 : 4;
                if (pre_warp == 0 && lane == 0) {
                    while (atomicAdd((int*)&pre_ready[pre_item], 0)
                           < epoch + 1)
                        __nanosleep(64);
                }
                asm volatile("bar.sync 2, 512;" ::: "memory");
                const int support_start = first_support + block * bandwidth;
                constexpr int length = 32;
                constexpr int next_length = 32;
                {
                    #pragma unroll
                    for (int q = 0; q < 2; ++q) {
                        const int row = pre_warp + q * 16;
                        if (lane < length) {
                            const int dst = __cvta_generic_to_shared(
                                &diagonal_tile[0][row][lane]);
                            const float* src = matrices + matrix_base
                                + (long long)(support_start + row) * n
                                + support_start + lane;
                            asm volatile(
                                "cp.async.ca.shared.global [%0], [%1], 4;"
                                :: "r"(dst), "l"(src));
                        }
                    }
                    asm volatile("cp.async.commit_group;");
                }
                const int next_start = support_start + bandwidth;
                {
                    #pragma unroll
                    for (int q = 0; q < 2; ++q) {
                        const int row = pre_warp + q * 16;
                        if (lane < length) {
                            const int dst = __cvta_generic_to_shared(
                                &lower_tile[0][row][lane]);
                            const float* src = matrices + matrix_base
                                + (long long)(next_start + row) * n
                                + support_start + lane;
                            asm volatile(
                                "cp.async.ca.shared.global [%0], [%1], 4;"
                                :: "r"(dst), "l"(src));
                        }
                    }
                    asm volatile("cp.async.commit_group;");
                }
                asm volatile("cp.async.wait_group 1;" ::: "memory");
                asm volatile("bar.sync 2, 512;" ::: "memory");

                for (int row = pre_warp; row < length; row += 16) {
                    float dot = 0.0f;
                    for (int j = lane; j < length; j += 32) {
                        const float tile_value = diagonal_tile[0]
                            [row > j ? row : j][row > j ? j : row];
                        dot += tile_value * vectors[block][j];
                    }
                    dot = warp_sum(dot);
                    if (lane == 0) right_projection[0][row] = dot;
                }
                asm volatile("bar.sync 2, 512;" ::: "memory");
                if (pre_warp == 0) {
                    float projection = 0.0f;
                    if (lane < length)
                        projection += vectors[block][lane]
                            * right_projection[0][lane];
                    projection = warp_sum(projection);
                    if (lane == 0) scalar[0] = projection;
                }
                asm volatile("bar.sync 2, 512;" ::: "memory");
                const float diagonal_scalar = scalar[0];
                for (int row = pre_warp; row < length; row += 16) {
                    const float u_row = vectors[block][row];
                    const float w_row = 2.0f
                        * (right_projection[0][row]
                           - u_row * diagonal_scalar);
                    for (int j = lane; j < length; j += 32) {
                        const float w_j = 2.0f
                            * (right_projection[0][j]
                               - vectors[block][j] * diagonal_scalar);
                        const float tile_value = diagonal_tile[0]
                            [row > j ? row : j][row > j ? j : row];
                        matrices[matrix_base
                            + (long long)(support_start + row) * n
                            + support_start + j]
                            = tile_value
                            - (w_row * vectors[block][j]
                               + u_row * w_j);
                    }
                }
                asm volatile("bar.sync 2, 512;" ::: "memory");
                asm volatile("cp.async.wait_group 0;" ::: "memory");
                asm volatile("bar.sync 2, 512;" ::: "memory");

                for (int row = pre_warp; row < length; row += 16) {
                    float dot = 0.0f;
                    for (int j = lane; j < next_length; j += 32)
                        dot += lower_tile[0][j][row]
                            * vectors[block + 1][j];
                    dot = warp_sum(dot);
                    if (lane == 0) right_projection[0][row] = dot;
                }
                for (int row = pre_warp; row < next_length; row += 16) {
                    float dot = 0.0f;
                    for (int j = lane; j < length; j += 32)
                        dot += lower_tile[0][row][j]
                            * vectors[block][j];
                    dot = warp_sum(dot);
                    if (lane == 0) left_projection[0][row] = dot;
                }
                asm volatile("bar.sync 2, 512;" ::: "memory");
                if (pre_warp == 0) {
                    float cross = 0.0f;
                    if (lane < length)
                        cross += vectors[block][lane]
                            * right_projection[0][lane];
                    cross = warp_sum(cross);
                    if (lane == 0) scalar[0] = cross;
                }
                asm volatile("bar.sync 2, 512;" ::: "memory");
                const float cross_scalar = scalar[0];
                for (int row = pre_warp; row < next_length; row += 16) {
                    for (int j = lane; j < length; j += 32) {
                        const float updated = lower_tile[0][row][j]
                            - 2.0f * left_projection[0][row]
                                * vectors[block][j]
                            - 2.0f * vectors[block + 1][row]
                                * right_projection[0][j]
                            + 4.0f * vectors[block + 1][row]
                                * cross_scalar * vectors[block][j];
                        matrices[matrix_base
                            + (long long)(next_start + row) * n
                            + support_start + j] = updated;
                    }
                }
                asm volatile("bar.sync 2, 512;" ::: "memory");
                __threadfence();
                asm volatile("bar.sync 2, 512;" ::: "memory");
                if (pre_warp == 0 && lane == 0)
                    atomicExch((int*)&ready0[block], epoch + 1);
                asm volatile("bar.sync 2, 512;" ::: "memory");
            }
        }
'''


def candidate_source(source):
    source = source.replace(sub._E1208_B32_MAIN_NAME, MAIN_NAME, 1)
    ready = "    __shared__ volatile int prefix_ready;\n"
    ready_new = ready + "    __shared__ volatile int pre_ready[2];\n"
    initialize = "    if (tid == 0) prefix_ready = 0;\n"
    initialize_new = initialize + "    if (tid < 2) pre_ready[tid] = 0;\n"
    if source.count(ready) != 1 or source.count(initialize) != 1:
        raise RuntimeError("E1663 readiness anchor changed")
    source = source.replace(ready, ready_new, 1)
    source = source.replace(initialize, initialize_new, 1)

    # Warp16 finishes E1661's prefix first, then the spare half-CTA enters the
    # two-block consumer.  Warp0--15 independently continue into the chain.
    chain = "        // The first column of H_k is all that is needed to create the next\n"
    if source.count(chain) != 2:
        raise RuntimeError("E1663 chain insertion anchor changed")
    source = source.replace(chain, PREUPDATE + chain)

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
        raise RuntimeError("E1663 downstream reflector publication changed")
    source = source.replace(publish_anchor, publish)

    skip_anchor = "            if (!active) continue;\n"
    skip = '''            if (diamond_second && diamond_first
                && rank == 0 && phase == 0)
                active = false;
            if (!active) continue;
'''
    if source.count(skip_anchor) != 1:
        raise RuntimeError("E1663 phase-0 removal anchor changed")
    return source.replace(skip_anchor, skip, 1)


@functools.cache
def main_kernel():
    source = candidate_source(sub._e1208_b32_main_source())
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source, MAIN_NAME), MAIN_NAME)


def storage(matrix):
    return torch.empty(
        (matrix.shape[0], 1024, 32, 64),
        device=matrix.device,
        dtype=torch.float32,
    )


@torch.no_grad()
def chase(matrix, candidate):
    output = matrix
    reflectors = storage(matrix)
    (main_kernel() if candidate else sub._e1208_b32_main_kernel()).launch(
        (matrix.shape[0] * 4, 1, 1),
        (1024, 1, 1),
        (output, reflectors),
    )
    tiles = (1024 - sub._E1208_B32_BOUNDARY + 31) // 32
    sub._e1208_b32_mirror_kernel().launch(
        (matrix.shape[0], tiles, tiles),
        (32, 8, 1),
        (output, matrix.shape[0]),
    )
    sub._e1208_b32_tail_kernel().launch(
        (matrix.shape[0] * 4, 1, 1),
        (1024, 1, 1),
        (output, reflectors),
    )
    return output, reflectors


@contextmanager
def patched(candidate):
    if candidate:
        sub._e549_band32_to_tridiagonal_n1024 = lambda matrix: chase(matrix, True)
    else:
        sub._e549_band32_to_tridiagonal_n1024 = ORIGINAL
    try:
        yield
    finally:
        sub._e549_band32_to_tridiagonal_n1024 = ORIGINAL


def parent(data, candidate):
    with patched(candidate):
        return sub.custom_kernel(data)


def elapsed(function):
    clear_l2_cache()
    begin, end = torch.cuda.Event(True), torch.cuda.Event(True)
    begin.record()
    output = function()
    end.record()
    end.synchronize()
    value = float(begin.elapsed_time(end))
    del output
    return value


def paired(production, candidate, pairs=24):
    for function in (production, candidate, candidate, production):
        output = function()
        del output
    torch.cuda.synchronize()
    samples = {"production": [], "candidate": []}
    savings = []
    for pair in range(pairs):
        order = (
            (("production", production), ("candidate", candidate))
            if pair % 2 == 0
            else (("candidate", candidate), ("production", production))
        )
        local = {}
        for name, function in order:
            local[name] = elapsed(function)
            samples[name].append(local[name])
        savings.append(local["production"] - local["candidate"])
    return {
        "production_median_ms": statistics.median(samples["production"]),
        "candidate_median_ms": statistics.median(samples["candidate"]),
        "paired_saving_median_ms": statistics.median(savings),
        "candidate_faster_pairs": sum(value > 0 for value in savings),
        "pairs": pairs,
        "samples_ms": samples,
        "paired_savings_ms": savings,
    }


def matrix_for(rotation=None):
    declared = 770002 if rotation is None else _combine(770002, rotation)
    return generate_input(60, 1024, 2, benchmark_input_seed(declared), "mixed")


@torch.no_grad()
def main():
    if digest() != EXPECTED:
        raise RuntimeError(f"source drift: {digest()}")
    band = assets.common_band()
    reference = chase(band.clone(), False)
    trial = chase(band.clone(), True)
    torch.cuda.synchronize()
    equality = difference(reference, trial)
    stage = None
    checker = None
    parent_ab = None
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
                    rotated_output = parent(rotated, True)
                    rotations.append(
                        {
                            "rotation": rotation,
                            "checker": list(
                                check_implementation(rotated, rotated_output)
                            ),
                        }
                    )
    result = {
        "experiment": "E1663 B32 rank0 phase-0 preupdate",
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
