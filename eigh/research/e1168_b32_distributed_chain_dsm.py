"""E1168: assemble the next B32 reflector-chain tiles directly in DSM.

For output column c+1, chain block b is the c-column lower tile b-1 shifted
by one row/column.  Its 31x31 interior comes from lower(b-1), its final column
comes from diagonal(b), and its lower-right corner comes from lower(b).
Consumers scatter those values into eight 32x32 DSM slots per rank while
performing the existing global update.  Rank 0 consumes the assembled tile
after the existing readiness dependency instead of reloading it globally.
"""

from __future__ import annotations

from contextlib import contextmanager
import functools
import hashlib
import json
from pathlib import Path
import statistics

import torch

import submission as sub
from reference import check_implementation
from research import e1057_b32_publish_barrier as harness
from research import e929_mixed1024_wavefront_b32 as route
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "70ce89b15a6a7f8511aa28d46b7259cb94660c1a991b3a814a34e886927291c8"
OUTPUT = ROOT / "results/e1168_b32_distributed_chain_dsm.json"
NAME = "e1168_b32_distributed_chain_dsm"
ORIGINAL = sub._e549_band32_to_tridiagonal_n1024


class Captured(Exception):
    pass


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def production_source():
    compiler = sub._fast_nvrtc_compile

    def capture(source, name):
        raise Captured(source, name)

    sub._fast_nvrtc_compile = capture
    try:
        sub._e549_band32_n1024_cluster4_kernel.__wrapped__()
    except Captured as result:
        return result.args
    finally:
        sub._fast_nvrtc_compile = compiler
    raise RuntimeError("source capture failed")


def dsm_chain():
    return r'''        // Consume the shifted chain tile assembled by the previous
        // column's diagonal/lower updates in distributed cluster shared memory.
        for (int block = 1; block < block_count; ++block) {
            const int dependency = min(block + 1, previous_blocks - 1);
            if (tid == 0) {
                while (atomicAdd((int*)&ready0[dependency], 0) < epoch)
                    __nanosleep(64);
            }
            __syncthreads();
            asm volatile("fence.acquire.cluster;" ::: "memory");
            const int previous_start = first_support + (block - 1) * bandwidth;
            const int support_start = previous_start + bandwidth;
            const int length = min(bandwidth, n - support_start);
            float* remote_chain = (float*)cluster.map_shared_rank(
                (float*)&published_chain[epoch & 1][block >> 2][0][0],
                block & 3);
            for (int row = warp; row < length; row += warps) {
                float dot = 0.0f;
                for (int j = lane; j < bandwidth; j += 32) {
                    const float h_column = (j == 0 ? 1.0f : 0.0f)
                        - 2.0f * vectors[block - 1][j]
                            * vectors[block - 1][0];
                    dot += remote_chain[row * 32 + j] * h_column;
                }
                dot = warp_sum(dot);
                if (lane == 0) vectors[block][row] = dot;
            }
            __syncthreads();
            if (warp == 0) {
                const int i0 = lane;
                const int i1 = lane + 32;
                float x0 = i0 < length ? vectors[block][i0] : 0.0f;
                float x1 = i1 < length ? vectors[block][i1] : 0.0f;
                float norm2 = warp_sum(x0 * x0 + x1 * x1);
                float alpha = lane == 0
                    ? (x0 >= 0.0f ? -sqrtf(norm2) : sqrtf(norm2)) : 0.0f;
                alpha = __shfl_sync(0xffffffffu, alpha, 0);
                if (lane == 0) x0 -= alpha;
                norm2 = warp_sum(x0 * x0 + x1 * x1);
                float inverse_norm = lane == 0 && norm2 > 1.0e-40f
                    ? rsqrtf(norm2) : 0.0f;
                inverse_norm = __shfl_sync(0xffffffffu, inverse_norm, 0);
                x0 *= inverse_norm;
                x1 *= inverse_norm;
                vectors[block][i0] = x0;
                vectors[block][i1] = x1;
                const long long destination = reflector_base
                    + ((long long)output_column * max_blocks + block)
                        * storage_band;
                reflectors[destination + i0] = x0;
                reflectors[destination + i1] = x1;
            }
            __syncthreads();
        }
'''


def candidate_source():
    source, old_name = production_source()
    source = source.replace(old_name, NAME, 1)
    shared = "    __shared__ float chain_tile[2][32][32];\n"
    replacement = shared + "    __shared__ float published_chain[2][8][32][32];\n"
    if source.count(shared) != 1:
        raise RuntimeError("shared anchor changed")
    source = source.replace(shared, replacement, 1)

    block_anchor = r'''            const int block = strided
                ? block_base + subgroup * 4
                : (quad ? block_base + subgroup : block_base);
            const int support_start = first_support + block * bandwidth;
            const int length = min(bandwidth, n - support_start);
'''
    block_new = block_anchor + r'''            float* chain_for_block = nullptr;
            float* chain_for_next = nullptr;
            if (diamond_first) {
                chain_for_block = (float*)cluster.map_shared_rank(
                    (float*)&published_chain[(epoch + 1) & 1]
                                            [block >> 2][0][0],
                    block & 3);
                const int next_block = min(block + 1, max_blocks - 1);
                chain_for_next = (float*)cluster.map_shared_rank(
                    (float*)&published_chain[(epoch + 1) & 1]
                                            [next_block >> 2][0][0],
                    next_block & 3);
            }
'''
    if source.count(block_anchor) != 1:
        raise RuntimeError("block anchor changed")
    source = source.replace(block_anchor, block_new, 1)

    diagonal = r'''                    const float tile_value =
                        diagonal_tile[subgroup][row][j];
                    matrices[matrix_base
                        + (long long)(support_start + row) * n
                        + support_start + j]
                        = tile_value
                        - (w_row * vectors[block][j] + u_row * w_j);'''
    diagonal_new = r'''                    const float tile_value =
                        diagonal_tile[subgroup][row][j];
                    const float updated = tile_value
                        - (w_row * vectors[block][j] + u_row * w_j);
                    matrices[matrix_base
                        + (long long)(support_start + row) * n
                        + support_start + j] = updated;
                    if (diamond_first && block > 0 && row > 0 && j == 0)
                        chain_for_block[(row - 1) * 32 + 31] = updated;'''
    if source.count(diagonal) != 1:
        raise RuntimeError(f"diagonal anchor {source.count(diagonal)}")
    source = source.replace(diagonal, diagonal_new, 1)

    cross_marker = r'''            asm volatile(
                "cp.async.wait_group 0;" ::: "memory");
            __syncwarp();

            // Both projections of the neighboring off-diagonal tile.'''
    cross_new = r'''            asm volatile(
                "cp.async.wait_group 0;" ::: "memory");
            __syncwarp();
            if (diamond_first && block > 0 && local_warp == 0 && lane < 31) {
                const int far_row = support_start + bandwidth;
                const int far_col = support_start - bandwidth + 1 + lane;
                chain_for_block[31 * 32 + lane] = far_row < n
                    ? matrices[matrix_base + (long long)far_row * n + far_col]
                    : 0.0f;
            }

            // Both projections of the neighboring off-diagonal tile.'''
    if source.count(cross_marker) != 1:
        raise RuntimeError("cross marker changed")
    source = source.replace(cross_marker, cross_new, 1)

    lower = r'''                    const float updated =
                        lower_tile[subgroup][row][j]
                        - 2.0f * left_projection[subgroup][row] * vectors[block][j]
                        - 2.0f * vectors[block + 1][row] * right_projection[subgroup][j]
                        + 4.0f * vectors[block + 1][row] * cross_scalar
                            * vectors[block][j];
                    matrices[matrix_base
                        + (long long)(next_start + row) * n
                        + support_start + j] = updated;'''
    lower_new = lower + r'''
                    if (diamond_first) {
                        if (row > 0 && j > 0)
                            chain_for_next[(row - 1) * 32 + j - 1] = updated;
                        if (block > 0 && row == 0 && j == 0)
                            chain_for_block[31 * 32 + 31] = updated;
                    }'''
    if source.count(lower) != 1:
        raise RuntimeError(f"lower anchor {source.count(lower)}")
    source = source.replace(lower, lower_new, 1)

    tail_start = r'''                const int tail_start = support_start + length;
                if (tail_start < n) {'''
    tail_start_new = r'''                const int tail_start = support_start + length;
                if (tail_start < n) {
                    if (diamond_first && block > 0 && local_warp == 0
                        && lane < 31) {
                        const int far_col = support_start - bandwidth + 1 + lane;
                        chain_for_block[31 * 32 + lane] = matrices[
                            matrix_base + (long long)tail_start * n + far_col];
                    }'''
    if source.count(tail_start) != 1:
        raise RuntimeError("tail start anchor changed")
    source = source.replace(tail_start, tail_start_new, 1)
    tail_store = r'''                            matrices[matrix_base
                                + (long long)(support_start + j) * n
                                + tail_start] = updated;'''
    tail_store_new = tail_store + r'''
                            if (diamond_first && block > 0 && j == 0)
                                chain_for_block[31 * 32 + 31] = updated;'''
    if source.count(tail_store) != 1:
        raise RuntimeError("tail store anchor changed")
    source = source.replace(tail_store, tail_store_new, 1)
    tail_publication = """                if (diamond_first) {
                    __syncthreads();
                    __threadfence();"""
    tail_publication_new = """                if (diamond_first) {
                    __syncthreads();
                    asm volatile("fence.release.cluster;" ::: "memory");
                    __threadfence();"""
    if source.count(tail_publication) != 1:
        raise RuntimeError("tail publication anchor changed")
    source = source.replace(tail_publication, tail_publication_new, 1)

    publication = """            __syncthreads();
            if (diamond_first) {
                __threadfence();"""
    publication_new = """            __syncthreads();
            if (diamond_first) {
                asm volatile("fence.release.cluster;" ::: "memory");
                __threadfence();"""
    if source.count(publication) != 1:
        raise RuntimeError("publication anchor changed")
    source = source.replace(publication, publication_new, 1)

    diamond = source.index("        } else {\n            if (rank == 0) {")
    chain_start = source.index(
        "        // The first column of H_k is all that is needed", diamond
    )
    chain_end = source.index("\n            }\n            cluster.sync();", chain_start)
    old_chain = source[chain_start:chain_end]
    if "const int dependency" not in old_chain:
        raise RuntimeError("diamond chain dependency missing")
    source = source[:chain_start] + dsm_chain() + source[chain_end:]

    first_wait = r'''                __syncthreads();
        // Generate v_0 directly from the target band column.'''
    first_wait_new = r'''                __syncthreads();
                asm volatile("fence.acquire.cluster;" ::: "memory");
        // Generate v_0 directly from the target band column.'''
    if source.count(first_wait) != 1:
        raise RuntimeError("first acquire anchor changed")
    return source.replace(first_wait, first_wait_new, 1)


@functools.cache
def kernel():
    return sub.CUDAKernel(sub._fast_nvrtc_compile(candidate_source(), NAME), NAME)


@torch.no_grad()
def chase(matrix):
    output = matrix.clone()
    reflectors = torch.empty(
        (matrix.shape[0], 1024, 32, 64), device=matrix.device
    )
    kernel().launch(
        (matrix.shape[0] * 4, 1, 1),
        (1024, 1, 1),
        (output, reflectors),
    )
    return output, reflectors


@contextmanager
def enabled(value):
    sub._e549_band32_to_tridiagonal_n1024 = chase if value else ORIGINAL
    try:
        yield
    finally:
        sub._e549_band32_to_tridiagonal_n1024 = ORIGINAL


@torch.no_grad()
def parent(data, value):
    with enabled(value):
        return sub.custom_kernel(data)


def elapsed(function):
    clear_l2_cache()
    begin, end = torch.cuda.Event(True), torch.cuda.Event(True)
    begin.record()
    output = function()
    end.record()
    end.synchronize()
    result = float(begin.elapsed_time(end))
    del output
    return result


def paired(old, new, pairs=24):
    old(); new(); new(); old(); torch.cuda.synchronize()
    base, trial, savings = [], [], []
    for index in range(pairs):
        order = (("base", old), ("trial", new))
        if index & 1:
            order = tuple(reversed(order))
        row = {name: elapsed(fn) for name, fn in order}
        base.append(row["base"])
        trial.append(row["trial"])
        savings.append(row["base"] - row["trial"])
    return {
        "baseline_median_ms": statistics.median(base),
        "candidate_median_ms": statistics.median(trial),
        "paired_saving_median_ms": statistics.median(savings),
        "wins": sum(value > 0 for value in savings),
        "pairs": pairs,
    }


@torch.no_grad()
def main():
    if digest() != EXPECTED:
        raise RuntimeError(digest())
    matrix = harness.matrix_for()
    band = route.common_band(matrix)
    baseline = ORIGINAL(band)
    trial = chase(band)
    equality = {
        "matrix": bool(torch.equal(baseline[0], trial[0])),
        "reflectors": bool(torch.equal(baseline[1], trial[1])),
        "matrix_max_abs": float((baseline[0] - trial[0]).abs().amax()),
        "reflectors_max_abs": float((baseline[1] - trial[1]).abs().amax()),
        "matrix_nonfinite": int((~torch.isfinite(trial[0])).sum()),
        "reflectors_nonfinite": int((~torch.isfinite(trial[1])).sum()),
    }
    checker = None
    stage = None
    parent_timing = None
    if equality["matrix"]:
        output = parent(matrix, True)
        checker = list(check_implementation(matrix, output))
        del output
        stage = paired(lambda: ORIGINAL(band), lambda: chase(band))
        if checker[0] and stage["paired_saving_median_ms"] >= 0.15:
            parent_timing = paired(
                lambda: parent(matrix, False),
                lambda: parent(matrix, True),
                20,
            )
    result = {
        "experiment": "E1168 B32 distributed DSM chain",
        "submission_sha256": EXPECTED,
        "equality": equality,
        "checker": checker,
        "stage_timing": stage,
        "parent_timing": parent_timing,
        "submission_sha256_at_finish": digest(),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
