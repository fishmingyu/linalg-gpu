"""E1169: move global chain-tile packing from rank 0 to update owners."""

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
from research import e1168_b32_distributed_chain_dsm as assets
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = assets.EXPECTED
OUTPUT = ROOT / "results/e1169_b32_distributed_chain_pack.json"
NAME = "e1169_b32_distributed_chain_pack"
ORIGINAL = sub._e549_band32_to_tridiagonal_n1024


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def packed_chain_consumer():
    return r'''        // Consume the shifted chain tile packed by its update owner.
        for (int block = 1; block < block_count; ++block) {
            int token = 0;
            if (tid == 0) {
                do {
                    token = atomicAdd((int*)&chain_ready0[block], 0);
                    if ((token >> 2) < epoch) __nanosleep(64);
                } while ((token >> 2) < epoch);
                chain_owner = token & 3;
            }
            __syncthreads();
            asm volatile("fence.acquire.cluster;" ::: "memory");
            const int previous_start = first_support + (block - 1) * bandwidth;
            const int support_start = previous_start + bandwidth;
            const int length = min(bandwidth, n - support_start);
            float* remote_chain = (float*)cluster.map_shared_rank(
                (float*)&published_chain[epoch & 1][block & 15][0][0],
                chain_owner);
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
            if (tid == 0)
                atomicExch((int*)&consumed0[block], epoch);
            __syncthreads();
        }
'''


def pack_code(indent="            "):
    return indent + r'''// Pack the next column's shifted chain tile after all
''' + indent + r'''// update-ready tokens for this CTA have been published.
''' + indent + r'''if (diamond_first && block > 0 && local_warp == 0 && lane == 0) {
''' + indent + r'''    while (atomicAdd((int*)&ready0[block - 1], 0) < epoch + 1)
''' + indent + r'''        __nanosleep(64);
''' + indent + r'''}
''' + indent + r'''__syncthreads();
''' + indent + r'''if (diamond_first && block >= 17 && local_warp == 0 && lane == 0) {
''' + indent + r'''    while (atomicAdd((int*)&consumed0[block - 16], 0) < epoch + 1)
''' + indent + r'''        __nanosleep(64);
''' + indent + r'''}
''' + indent + r'''__syncthreads();
''' + indent + r'''if (diamond_first && block > 0) {
''' + indent + r'''    const int future_row = first_support + 1 + block * bandwidth;
''' + indent + r'''    const int future_col = first_support + 1
''' + indent + r'''        + (block - 1) * bandwidth;
''' + indent + r'''    #pragma unroll
''' + indent + r'''    for (int q = 0; q < tile_copies; ++q) {
''' + indent + r'''        const int row = local_warp + q * local_warps;
''' + indent + r'''        if (future_row + row < n && lane < bandwidth) {
''' + indent + r'''            const int dst = __cvta_generic_to_shared(
''' + indent + r'''                &published_chain[(epoch + 1) & 1]
''' + indent + r'''                                [block & 15][row][lane]);
''' + indent + r'''            const float* src = matrices + matrix_base
''' + indent + r'''                + (long long)(future_row + row) * n
''' + indent + r'''                + future_col + lane;
''' + indent + r'''            asm volatile(
''' + indent + r'''                "cp.async.ca.shared.global [%0], [%1], 4;"
''' + indent + r'''                :: "r"(dst), "l"(src));
''' + indent + r'''        }
''' + indent + r'''    }
''' + indent + r'''    asm volatile("cp.async.commit_group;");
''' + indent + r'''    asm volatile("cp.async.wait_group 0;" ::: "memory");
''' + indent + r'''}
''' + indent + r'''__syncthreads();
''' + indent + r'''if (diamond_first && block > 0) {
''' + indent + r'''    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
''' + indent + r'''    asm volatile("fence.release.cluster;" ::: "memory");
''' + indent + r'''    if (local_warp == 0 && lane == 0)
''' + indent + r'''        atomicExch((int*)&chain_ready0[block],
''' + indent + r'''                   ((epoch + 1) << 2) | rank);
''' + indent + r'''}
''' + indent + r'''__syncthreads();
'''


def candidate_source():
    source, old_name = assets.production_source()
    source = source.replace(old_name, NAME, 1)
    shared = "    __shared__ float chain_tile[2][32][32];\n"
    shared_new = shared + r'''    __shared__ float published_chain[2][16][32][32];
    __shared__ volatile int chain_ready[32];
    __shared__ volatile int consumed[32];
    __shared__ int chain_owner;
    volatile int* chain_ready0 = (volatile int*)cluster.map_shared_rank(
        (int*)chain_ready, 0);
    volatile int* consumed0 = (volatile int*)cluster.map_shared_rank(
        (int*)consumed, 0);
    if (tid < 32) {
        chain_ready[tid] = 0;
        consumed[tid] = 0;
    }
'''
    if source.count(shared) != 1:
        raise RuntimeError("shared anchor changed")
    source = source.replace(shared, shared_new, 1)

    diamond = source.index("        } else {\n            if (rank == 0) {")
    chain_start = source.index(
        "        // The first column of H_k is all that is needed", diamond
    )
    chain_end = source.index("\n            }\n            cluster.sync();", chain_start)
    old_chain = source[chain_start:chain_end]
    if "const int dependency" not in old_chain:
        raise RuntimeError("diamond chain dependency missing")
    source = source[:chain_start] + packed_chain_consumer() + source[chain_end:]

    first_wait = r'''                __syncthreads();
        // Generate v_0 directly from the target band column.'''
    first_wait_new = r'''                __syncthreads();
                asm volatile("fence.acquire.cluster;" ::: "memory");
        // Generate v_0 directly from the target band column.'''
    if source.count(first_wait) != 1:
        raise RuntimeError("first acquire anchor changed")
    source = source.replace(first_wait, first_wait_new, 1)

    tail_publication = r'''                if (diamond_first) {
                    __syncthreads();
                    __threadfence();
                    __syncthreads();
                    if (local_warp == 0 && lane == 0)
                        atomicExch((int*)&ready0[block], epoch + 1);
                    __syncthreads();
                }
                continue;'''
    tail_new = tail_publication[:-len("                continue;")] + pack_code(
        "                "
    ) + "                continue;"
    if source.count(tail_publication) != 1:
        raise RuntimeError("tail publication anchor changed")
    source = source.replace(tail_publication, tail_new, 1)

    main_publication = r'''            if (diamond_first) {
                __threadfence();
                __syncthreads();
                if (local_warp == 0 && lane == 0)
                    atomicExch((int*)&ready0[block], epoch + 1);
                __syncthreads();
            }
        }
        if (!diamond_first) cluster.sync();'''
    main_new = main_publication[:-len(
        "        }\n        if (!diamond_first) cluster.sync();"
    )] + pack_code() + "        }\n        if (!diamond_first) cluster.sync();"
    if source.count(main_publication) != 1:
        raise RuntimeError("main publication anchor changed")
    return source.replace(main_publication, main_new, 1)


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
        "experiment": "E1169 B32 distributed chain pack",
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
