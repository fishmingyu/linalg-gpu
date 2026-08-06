"""E1669: dedicated B32 producer plus three current-quad consumers.

Unlike the old one-block DSM pipeline, this keeps the production 8-warp-per-
block quad update mapping.  Rank0 only produces reflectors.  Ranks1--3 consume
contiguous groups of four as soon as each group is published, eliminating
rank0's post-producer phase-0 pair while retaining the continuous column
diamond.  Research only; bitwise equality gates timing.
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


OUTPUT = ROOT / "results/e1669_b32_dedicated_producer_quad_consumers.json"
MAIN_NAME = "e1669_b32_lower_main_producer_quad3"


def candidate_source():
    source = sub._e1208_b32_main_source().replace(
        sub._E1208_B32_MAIN_NAME, MAIN_NAME, 1
    )
    declaration = '''    __shared__ volatile int ready[32];
    __shared__ volatile int prefix_ready;
    volatile int* ready0 = (volatile int*)cluster.map_shared_rank(
        (int*)ready, 0);
    if (tid < 32) ready[tid] = 0;
    if (tid == 0) prefix_ready = 0;
    cluster.sync();
'''
    replacement = '''    __shared__ volatile int ready[32];
    __shared__ volatile int produced[32];
    __shared__ volatile int prefix_ready;
    volatile int* ready0 = (volatile int*)cluster.map_shared_rank(
        (int*)ready, 0);
    volatile int* produced0 = (volatile int*)cluster.map_shared_rank(
        (int*)produced, 0);
    float* vectors0 = cluster.map_shared_rank(&vectors[0][0], 0);
    if (tid < 32) {
        ready[tid] = 0;
        produced[tid] = 0;
    }
    if (tid == 0) prefix_ready = 0;
    cluster.sync();
'''
    if source.count(declaration) != 1:
        raise RuntimeError("E1669 shared publication anchor changed")
    source = source.replace(declaration, replacement, 1)

    begin = source.index("        } else {\n            if (rank == 0) {")
    end_marker = "\n        // Prefix update completed concurrently in rank0 warp16."
    end = source.index(end_marker, begin)
    producer = source[begin:end]
    barrier = '        if (warp < 16) asm volatile("bar.sync 1, 512;" ::: "memory");\n'
    first_publish = barrier + (
        "        if (tid == 0) "
        "atomicExch((int*)&produced0[0], epoch + 1);\n"
    )
    if producer.count(barrier) != 4:
        raise RuntimeError(f"E1669 producer barrier count {producer.count(barrier)}")
    producer = producer.replace(barrier, first_publish, 1)
    tail = '''            }
            if (warp < 16) asm volatile("bar.sync 1, 512;" ::: "memory");
        }

            }
            cluster.sync();
            for (int index = tid; index < block_count * storage_band;
                 index += blockDim.x) {
                const int block = index / storage_band;
                const int item = index - block * storage_band;
                vectors[block][item] = reflectors[
                    reflector_base
                    + ((long long)output_column * max_blocks + block)
                        * storage_band + item];
            }
            __syncthreads();
        }
'''
    tail_new = '''            }
            if (warp < 16) asm volatile("bar.sync 1, 512;" ::: "memory");
            if (tid == 0)
                atomicExch((int*)&produced0[block], epoch + 1);
        }

            // Keep rank0's E1661 prefix warp in the same column lifetime as
            // the producer warps without waiting for the consumer CTAs.
            __syncthreads();

            }
        }
'''
    if producer.count(tail) != 1:
        raise RuntimeError("E1669 producer tail changed")
    producer = producer.replace(tail, tail_new, 1)
    source = source[:begin] + producer + source[end:]

    phase_start = source.index("        for (int phase = 0; phase < 6; ++phase)")
    anchor = '''            const int support_start = first_support + block * bandwidth;
            const int length = min(bandwidth, n - support_start);

            {
'''
    location = source.find(anchor, phase_start)
    if location < 0 or source.find(anchor, location + 1) >= 0:
        raise RuntimeError("E1669 phase staging anchor changed")
    streamed = '''            const int support_start = first_support + block * bandwidth;
            const int length = min(bandwidth, n - support_start);

            if (diamond_second) {
                const bool load_next = block + 1 < block_count
                    && (strided || !quad || subgroup == 3);
                const int required = load_next ? block + 1 : block;
                if (local_warp == 0 && lane == 0) {
                    while (atomicAdd((int*)&produced0[required], 0)
                           < epoch + 1)
                        __nanosleep(64);
                }
                __syncthreads();
                for (int item = local_warp * 32 + lane;
                     item < storage_band;
                     item += local_warps * 32) {
                    vectors[block][item] =
                        vectors0[block * storage_band + item];
                    if (load_next)
                        vectors[block + 1][item] =
                            vectors0[(block + 1) * storage_band + item];
                }
                __syncthreads();
            }

            {
'''
    source = source[:location] + source[location:].replace(anchor, streamed, 1)

    # Override the production mapping only on streamed columns.  Full quads
    # are distributed round-robin over ranks1--3; a final partial group uses
    # one scalar block per consumer in the following phase.
    mapping_end = '''            if (!active) continue;
            const int subgroup =
'''
    mapping_new = '''            if (diamond_second) {
                active = false;
                quad = false;
                pair = false;
                strided = false;
                if (rank > 0) {
                    // Never place the final block in a quad: it takes the
                    // identity-tail branch, whose CTA barriers cannot diverge
                    // from the neighboring cross-tile branches.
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
            }
            if (!active) continue;
            const int subgroup =
'''
    if source.count(mapping_end) != 1:
        raise RuntimeError("E1669 schedule override anchor changed")
    source = source.replace(mapping_end, mapping_new, 1)
    waits = (
        ('''                if (tid == 0) {
                    while (atomicAdd((int*)&ready0[1], 0) < epoch)
                        __nanosleep(64);
                }
                __syncthreads();''',
         '''                if (tid == 0) {
                    while (atomicAdd((int*)&ready0[1], 0) < epoch)
                        __nanosleep(64);
                }
                asm volatile("fence.acquire.gpu;" ::: "memory");
                __syncthreads();'''),
        ('''            if (tid == 0) {
                while (atomicAdd((int*)&ready0[dependency], 0) < epoch)
                    __nanosleep(64);
            }
            if (warp < 16)''',
         '''            if (tid == 0) {
                while (atomicAdd((int*)&ready0[dependency], 0) < epoch)
                    __nanosleep(64);
            }
            asm volatile("fence.acquire.gpu;" ::: "memory");
            if (warp < 16)'''),
        ('''                if (local_warp == 0 && lane == 0) {
                    while (atomicAdd((int*)&produced0[required], 0)
                           < epoch + 1)
                        __nanosleep(64);
                }
                __syncthreads();''',
         '''                if (local_warp == 0 && lane == 0) {
                    while (atomicAdd((int*)&produced0[required], 0)
                           < epoch + 1)
                        __nanosleep(64);
                }
                asm volatile("fence.acquire.cluster;" ::: "memory");
                __syncthreads();'''),
    )
    for old, new in waits:
        if source.count(old) != 1:
            raise RuntimeError("E1669 acquire-fence anchor changed")
        source = source.replace(old, new, 1)
    return source


@functools.cache
def main_kernel():
    source = candidate_source()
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
        "experiment": "E1669 B32 dedicated producer current-quad consumers",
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
