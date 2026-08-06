"""E1535: stream B32 reflectors from the producer into the update diamond.

Production constructs every reflector for a column on cluster rank zero, then
holds ranks one--three at a cluster barrier before any tile update starts.  NCU
attributes 255k/336k barrier-stall samples to that wait.  This prototype keeps
the production arithmetic and ownership, but publishes each reflector through
a rank-zero DSM flag.  Consumer ranks load only the two reflectors needed by an
active tile and may start while rank zero continues the chain.
"""

from __future__ import annotations

from contextlib import contextmanager
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import statistics

import torch

import submission as sub
from reference import check_implementation
from research import e929_mixed1024_wavefront_b32 as route
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "762521adb8c1a541167179e90463e47eb76c400d1166820b646deae10f8ceb03"
OUTPUT = ROOT / "results/e1535_b32_streaming_reflector_diamond.json"
NAME = "e1535_b32_lower_main_streaming_reflectors"
ORIGINAL = sub._e549_band32_to_tridiagonal_n1024


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def streaming_source():
    source = sub._e1208_b32_main_source().replace(
        sub._E1208_B32_MAIN_NAME, NAME, 1
    )
    source = source.replace(
        'extern "C" __global__ __cluster_dims__(4, 1, 1) void ' + NAME,
        'extern "C" __global__ __cluster_dims__(4, 1, 1) '
        '__launch_bounds__(1024, 1) void ' + NAME,
        1,
    )
    declaration = """    __shared__ volatile int ready[32];
    volatile int* ready0 = (volatile int*)cluster.map_shared_rank(
        (int*)ready, 0);
    if (tid < 32) ready[tid] = 0;
"""
    replacement = """    __shared__ volatile int ready[32];
    __shared__ volatile int produced[32];
    __shared__ volatile int local_produced[4];
    volatile int* ready0 = (volatile int*)cluster.map_shared_rank(
        (int*)ready, 0);
    volatile int* produced0 = (volatile int*)cluster.map_shared_rank(
        (int*)produced, 0);
    if (tid < 32) {
        ready[tid] = 0;
        produced[tid] = 0;
    }
    if (tid < 4) local_produced[tid] = 0;
"""
    if source.count(declaration) != 1:
        raise RuntimeError("shared flag declaration changed")
    source = source.replace(declaration, replacement, 1)

    producer_begin = source.index("        } else {\n            if (rank == 0) {")
    update_begin = source.index("\n        // Only rank 0 owns the prefix row/column.", producer_begin)
    producer = source[producer_begin:update_begin]

    first_barrier = '        if (warp < 16) asm volatile("bar.sync 1, 512;" ::: "memory");\n'
    first_publish = """        if (warp == 0) __threadfence();
        if (warp < 16) asm volatile("bar.sync 1, 512;" ::: "memory");
        if (tid == 0) atomicExch((int*)&produced0[0], epoch + 1);
"""
    if producer.count(first_barrier) != 4:
        raise RuntimeError(f"producer barrier count {producer.count(first_barrier)}")
    producer = producer.replace(first_barrier, first_publish, 1)

    loop_tail = """            }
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
"""
    loop_tail_new = """            }
            if (warp == 0) __threadfence();
            if (warp < 16) asm volatile("bar.sync 1, 512;" ::: "memory");
            if (tid == 0)
                atomicExch((int*)&produced0[block], epoch + 1);
        }

            }
        }
"""
    if producer.count(loop_tail) != 1:
        raise RuntimeError("producer tail changed")
    producer = producer.replace(loop_tail, loop_tail_new, 1)
    source = source[:producer_begin] + producer + source[update_begin:]

    block_anchor = """            const int block = strided
                ? block_base + subgroup * 4
                : (quad ? block_base + subgroup : block_base);
            const int support_start = first_support + block * bandwidth;
"""
    block_stream = block_anchor
    if source.count(block_anchor) != 1:
        raise RuntimeError("update block anchor changed")
    source = source.replace(block_anchor, block_stream, 1)
    active_anchor = """            if (!active) continue;
            const int subgroup =
"""
    frontier = """            if (diamond_second && phase < 2) {
                const int required = phase == 0
                    ? min(8, block_count - 1) : block_count - 1;
                if (phase == 0 && tid < previous_blocks) {
                    while (atomicAdd((int*)&ready0[tid], 0) < epoch)
                        __nanosleep(64);
                }
                if (tid == 0) {
                    while (atomicAdd((int*)&produced0[required], 0)
                           < epoch + 1)
                        __nanosleep(64);
                }
                __syncthreads();
                const int load_blocks = phase == 0
                    ? min(9, block_count) : block_count;
                for (int index = tid; index < load_blocks * storage_band;
                     index += blockDim.x) {
                    const int vector_block = index / storage_band;
                    const int item = index - vector_block * storage_band;
                    vectors[vector_block][item] = reflectors[
                        reflector_base
                        + ((long long)output_column * max_blocks
                           + vector_block) * storage_band + item];
                }
                __syncthreads();
            }
            if (!active) continue;
            const int subgroup =
"""
    if source.count(active_anchor) != 1:
        raise RuntimeError("frontier anchor changed")
    source = source.replace(active_anchor, frontier, 1)
    return source


@lru_cache(maxsize=1)
def main_kernel():
    return sub.CUDAKernel(sub._fast_nvrtc_compile(streaming_source(), NAME), NAME)


@torch.no_grad()
def candidate(matrix):
    batch = matrix.shape[0]
    output = matrix.clone()
    reflectors = torch.empty(
        (batch, 1024, 32, 64), device=matrix.device, dtype=torch.float32
    )
    main_kernel().launch(
        (batch * 4, 1, 1), (1024, 1, 1), (output, reflectors)
    )
    tiles = (1024 - sub._E1208_B32_BOUNDARY + 31) // 32
    sub._e1208_b32_mirror_kernel().launch(
        (batch, tiles, tiles), (32, 8, 1), (output, batch)
    )
    sub._e1208_b32_tail_kernel().launch(
        (batch * 4, 1, 1), (1024, 1, 1), (output, reflectors)
    )
    return output, reflectors


@contextmanager
def patched(enabled):
    sub._e549_band32_to_tridiagonal_n1024 = candidate if enabled else ORIGINAL
    try:
        yield
    finally:
        sub._e549_band32_to_tridiagonal_n1024 = ORIGINAL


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


def paired(base, trial, pairs):
    for function in (base, trial, trial, base):
        function()
    torch.cuda.synchronize()
    rows = []
    for index in range(pairs):
        arms = (("base", base), ("trial", trial))
        if index & 1:
            arms = arms[::-1]
        rows.append({name: elapsed(fn) for name, fn in arms})
    savings = [row["base"] - row["trial"] for row in rows]
    return {
        "base_median_ms": statistics.median(row["base"] for row in rows),
        "candidate_median_ms": statistics.median(row["trial"] for row in rows),
        "paired_saving_median_ms": statistics.median(savings),
        "wins": sum(value > 0 for value in savings),
        "pairs": pairs,
        "savings_ms": savings,
    }


@torch.no_grad()
def main():
    if digest() != EXPECTED:
        raise RuntimeError(digest())
    data = route.matrix_for()
    band = route.common_band(data)
    main_kernel()
    reference = ORIGINAL(band)
    trial = candidate(band)
    equality = {
        "matrix": bool(torch.equal(reference[0], trial[0])),
        "reflectors": bool(torch.equal(reference[1], trial[1])),
        "matrix_max_abs": float((reference[0] - trial[0]).abs().amax()),
        "reflectors_max_abs": float((reference[1] - trial[1]).abs().amax()),
        "matrix_finite": bool(torch.isfinite(trial[0]).all()),
        "reflectors_finite": bool(torch.isfinite(trial[1]).all()),
    }

    def parent(enabled):
        with patched(enabled):
            return sub.custom_kernel(data)

    output = parent(True)
    checker = list(check_implementation(data, output))
    stage = None
    parent_timing = None
    if checker[0] and equality["matrix"] and equality["reflectors"]:
        stage = paired(lambda: ORIGINAL(band), lambda: candidate(band), 24)
        if stage["paired_saving_median_ms"] >= 0.20:
            parent_timing = paired(lambda: parent(False), lambda: parent(True), 24)
    result = {
        "experiment": "E1535 B32 streaming-reflector diamond",
        "submission_sha256": EXPECTED,
        "default_queue_only": True,
        "band_shape": list(band.shape),
        "equality": equality,
        "checker": checker,
        "stage": stage,
        "parent": parent_timing,
        "decision": (
            "CONTINUE_ROBUSTNESS"
            if parent_timing is not None
            and parent_timing["paired_saving_median_ms"] >= 0.20
            and parent_timing["wins"] >= 16
            else "NO_GO"
        ),
        "submission_sha256_at_finish": digest(),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
