"""E1055: full B32 persistent adjacent-pair diamond.

Generalizes E1054's bitwise two-column proof.  For every even column whose
active band has at least sixteen 32x32 blocks, all four cluster ranks update
the first sixteen blocks.  Rank 0 then constructs the odd-column reflector
chain while ranks 1--3 consume the remaining even-column tiles.  DSM epoch
flags encode the exact two-block lookahead.  The odd update starts only after
one cluster convergence, so production tile arithmetic and output order are
unchanged.  Short late columns use the same tile body without overlap.
"""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import statistics

import torch

import submission as sub
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research import e1054_b32_pair_diamond as pair
from research import e929_mixed1024_wavefront_b32 as route
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = pair.EXPECTED
OUTPUT = ROOT / "results/e1055_b32_full_diamond.json"
NAME = "e1055_b32_n1024_cluster4_full_diamond"
ORIGINAL = sub._e549_band32_to_tridiagonal_n1024
DEBUG_END = int(os.environ.get("E1055_DEBUG_END", "1022"))
DIAMOND_START = int(os.environ.get("E1055_DIAMOND_START", "0"))
DIAMOND_END = int(os.environ.get("E1055_DIAMOND_END", "1022"))
TIMING_PAIRS = int(os.environ.get("E1055_TIMING_PAIRS", "20"))


def source_hash():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def candidate_source():
    source = pair.BASE_SOURCE.replace(pair.BASE_NAME, NAME, 1)
    if DEBUG_END != 1022:
        old = "    for (int output_column = 0; output_column < n - 2; ++output_column) {"
        new = f"    for (int output_column = 0; output_column < {DEBUG_END}; ++output_column) {{"
        if source.count(old) != 1:
            raise RuntimeError("debug output range anchor changed")
        source = source.replace(old, new, 1)

    shared = "    __shared__ float chain_tile[2][32][32];\n"
    shared_new = shared + """    __shared__ volatile int ready[32];
    volatile int* ready0 = (volatile int*)cluster.map_shared_rank(
        (int*)ready, 0);
    if (tid < 32) ready[tid] = 0;
    cluster.sync();
"""
    if source.count(shared) != 1:
        raise RuntimeError("shared ready anchor changed")
    source = source.replace(shared, shared_new, 1)

    loop_header = """        const int remaining = n - output_column - 2;
        const int block_count = (remaining + bandwidth - 1) / bandwidth;
        const int first_support = output_column + 1;
"""
    loop_header_new = loop_header + f"""        const bool diamond_first =
            ((output_column & 1) == 0)
            && output_column + 1 < n - 2
            && output_column >= {DIAMOND_START}
            && output_column < {DIAMOND_END}
            && block_count >= 17;
        const int previous_blocks =
            (n - (output_column - 1) - 2 + bandwidth - 1) / bandwidth;
        const bool diamond_second =
            ((output_column & 1) != 0)
            && output_column - 1 >= {DIAMOND_START}
            && output_column - 1 < {DIAMOND_END}
            && previous_blocks >= 17;
        const int epoch = (output_column >> 1) + 1;
"""
    if source.count(loop_header) != 1:
        raise RuntimeError("column metadata anchor changed")
    source = source.replace(loop_header, loop_header_new, 1)

    chain_begin = source.index(
        "        // Generate v_0 directly from the target band column.\n"
    )
    chain_edge = "        cluster.sync();\n\n        // Only rank 0 owns the prefix row/column.\n"
    chain_end = source.index(chain_edge, chain_begin)
    chain = source[chain_begin:chain_end]
    block_loop = "        for (int block = 1; block < block_count; ++block) {"
    wait = block_loop + """
            const int dependency = min(block + 1, previous_blocks - 1);
            if (tid == 0) {
                while (atomicAdd((int*)&ready0[dependency], 0) < epoch)
                    __nanosleep(64);
            }
            __syncthreads();"""
    if chain.count(block_loop) != 1:
        raise RuntimeError("chain loop anchor changed")
    waited_chain = chain.replace(block_loop, wait, 1)

    replacement = """        if (!diamond_second) {
""" + chain + """            cluster.sync();
        } else {
            if (rank == 0) {
                if (tid == 0) {
                    while (atomicAdd((int*)&ready0[1], 0) < epoch)
                        __nanosleep(64);
                }
                __syncthreads();
""" + waited_chain + """            }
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

        // Only rank 0 owns the prefix row/column.
"""
    source = source[:chain_begin] + replacement + source[chain_end + len(chain_edge):]

    old_header = """        for (int block_wave = rank; block_wave < block_count; block_wave += (block_wave + 13 < block_count ? 16 : 4)) {
            const bool quad = block_wave + 13 < block_count;
            const int subgroup = quad ? (warp >> 3) : 0;
            const int local_warp = quad ? (warp & 7) : warp;
            const int local_warps = quad ? 8 : warps;
            const int block = block_wave + subgroup * 4;"""
    new_header = """        // A phase owns either four complete tiles (one per
        // 8-warp subgroup) or one scalar tail tile (the full CTA).
        // A quad may never contain the last spatial block: that block takes
        // the tail branch, whose CTA barriers would diverge from its three
        // sibling subgroups.  Reserve the final 1--4 blocks for full CTAs.
        const int full_groups = (block_count - 1) >> 2;
        const int tail_count = block_count - (full_groups << 2);
        for (int phase = 0; phase < 5; ++phase) {
            bool active = false;
            bool quad = false;
            bool strided = false;
            int block_base = 0;
            if (diamond_first) {
                if (phase == 0) {
                    active = true;
                    quad = true;
                    strided = true;
                    block_base = rank;
                } else if ((phase == 1 || phase == 2) && rank > 0) {
                    const int group = 4 + (phase - 1) * 3 + (rank - 1);
                    active = group < full_groups;
                    quad = active;
                    block_base = group << 2;
                } else if (phase == 3 && rank > 0) {
                    const int item = rank - 1;
                    active = item < min(tail_count, 3);
                    block_base = (full_groups << 2) + item;
                } else if (phase == 4 && rank == 1 && tail_count == 4) {
                    active = true;
                    block_base = (full_groups << 2) + 3;
                }
            } else {
                // Reconstruct the exact production recurrence for every
                // non-producer column.  Keeping this mapping is important:
                // a generic contiguous-group schedule costs ~0.6 ms even
                // when the diamond is enabled in only a short window.
                int production_wave = rank;
                #pragma unroll
                for (int prior = 0; prior < phase; ++prior) {
                    if (production_wave < block_count)
                        production_wave +=
                            production_wave + 13 < block_count ? 16 : 4;
                }
                active = production_wave < block_count;
                quad = active && production_wave + 13 < block_count;
                strided = quad;
                block_base = production_wave;
            }
            if (!active) continue;
            const int subgroup = quad ? (warp >> 3) : 0;
            const int local_warp = quad ? (warp & 7) : warp;
            const int local_warps = quad ? 8 : warps;
            const int block = strided
                ? block_base + subgroup * 4
                : (quad ? block_base + subgroup : block_base);"""
    if source.count(old_header) != 1:
        raise RuntimeError("update schedule anchor changed")
    source = source.replace(old_header, new_header, 1)

    publish = """                if (diamond_first) {
                    __syncthreads();
                    __threadfence();
                    __syncthreads();
                    if (local_warp == 0 && lane == 0)
                        atomicExch((int*)&ready0[block], epoch);
                    __syncthreads();
                }
"""
    tail_continue = "                continue;\n            }\n            const int next_start"
    if source.count(tail_continue) != 1:
        raise RuntimeError("tail publish anchor changed")
    source = source.replace(
        tail_continue,
        publish + "                continue;\n            }\n            const int next_start",
        1,
    )

    loop_end = """            __syncthreads();
        }
        cluster.sync();
    }
}"""
    loop_end_new = """            __syncthreads();
            if (diamond_first) {
                __threadfence();
                __syncthreads();
                if (local_warp == 0 && lane == 0)
                    atomicExch((int*)&ready0[block], epoch);
                __syncthreads();
            }
        }
        if (!diamond_first) cluster.sync();
    }
}"""
    if source.count(loop_end) != 1:
        raise RuntimeError("final convergence anchor changed")
    return source.replace(loop_end, loop_end_new, 1)


@sub.memo(maxsize=1)
def candidate_kernel():
    return sub.CUDAKernel(
        sub._fast_nvrtc_compile(candidate_source(), NAME), NAME
    )


@torch.no_grad()
def chase(matrix):
    output = matrix.clone()
    reflectors = torch.empty(
        (matrix.shape[0], 1024, 32, 64),
        device=matrix.device,
        dtype=torch.float32,
    )
    candidate_kernel().launch(
        (matrix.shape[0] * 4, 1, 1),
        (1024, 1, 1),
        (output, reflectors),
    )
    return output, reflectors


def matrix_for(rotation=None):
    declared = 770002 if rotation is None else _combine(770002, rotation)
    return generate_input(
        60, 1024, 2, benchmark_input_seed(declared), "mixed"
    )


@contextmanager
def patched(enabled):
    sub._e549_band32_to_tridiagonal_n1024 = chase if enabled else ORIGINAL
    try:
        yield
    finally:
        sub._e549_band32_to_tridiagonal_n1024 = ORIGINAL


@torch.no_grad()
def parent(matrix, enabled):
    with patched(enabled):
        return sub.custom_kernel(matrix)


def elapsed(function):
    clear_l2_cache()
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    begin.record()
    output = function()
    end.record()
    end.synchronize()
    value = float(begin.elapsed_time(end))
    del output
    return value


def paired(old, new, pairs):
    old(); new(); new(); old(); torch.cuda.synchronize()
    base, trial, savings = [], [], []
    for index in range(pairs):
        arms = (("old", old), ("new", new))
        if index & 1:
            arms = tuple(reversed(arms))
        row = {}
        for name, function in arms:
            row[name] = elapsed(function)
        base.append(row["old"])
        trial.append(row["new"])
        savings.append(row["old"] - row["new"])
    return {
        "base_median_ms": statistics.median(base),
        "candidate_median_ms": statistics.median(trial),
        "paired_saving_median_ms": statistics.median(savings),
        "wins": sum(value > 0 for value in savings),
        "pairs": pairs,
        "base_samples_ms": base,
        "candidate_samples_ms": trial,
        "paired_savings_ms": savings,
    }


def stage_difference(a, b):
    return {
        "matrix_bitwise": bool(torch.equal(a[0], b[0])),
        "reflectors_bitwise": bool(torch.equal(a[1], b[1])),
        "matrix_max_abs": float((a[0] - b[0]).abs().amax().item()),
        "reflectors_max_abs": float((a[1] - b[1]).abs().amax().item()),
    }


@torch.no_grad()
def main():
    digest = source_hash()
    if digest != EXPECTED:
        raise RuntimeError(f"source drift: {digest}")
    if torch.cuda.current_stream() != torch.cuda.default_stream():
        raise RuntimeError("default CUDA queue required")

    matrix = matrix_for()
    band = route.common_band(matrix)
    if DEBUG_END != 1022:
        candidate_stage = chase(band)
        torch.cuda.synchronize()
        print(json.dumps({
            "debug_end": DEBUG_END,
            "band_batch": int(band.shape[0]),
            "finite": bool(torch.isfinite(candidate_stage[0]).all().item()),
        }), flush=True)
        return
    production_stage = ORIGINAL(band)
    candidate_stage = chase(band)
    equality = stage_difference(production_stage, candidate_stage)
    output = parent(matrix, True)
    checker = list(check_implementation(matrix, output))
    del output

    stage_timing = None
    parent_timing = None
    rotations = []
    if checker[0] and equality["matrix_bitwise"] and equality["reflectors_bitwise"]:
        stage_timing = paired(
            lambda: ORIGINAL(band), lambda: chase(band), pairs=TIMING_PAIRS
        )
        if stage_timing["paired_saving_median_ms"] >= 0.30:
            parent_timing = paired(
                lambda: parent(matrix, False),
                lambda: parent(matrix, True),
                pairs=16,
            )
        if parent_timing is not None and parent_timing["paired_saving_median_ms"] >= 0.25:
            for rotation in (17, 5907, 99173, 20260703, 3, 42, 123, 1729):
                rotated = matrix_for(rotation)
                rotated_output = parent(rotated, True)
                rotations.append({
                    "rotation": rotation,
                    "checker": list(check_implementation(rotated, rotated_output)),
                })
                del rotated, rotated_output

    promote = (
        len(rotations) == 8
        and all(row["checker"][0] for row in rotations)
        and parent_timing is not None
        and parent_timing["paired_saving_median_ms"] >= 0.25
    )
    result = {
        "experiment": "E1055 full B32 persistent adjacent-pair diamond",
        "submission_sha256": digest,
        "band_batch": int(band.shape[0]),
        "diamond_window": [DIAMOND_START, DIAMOND_END],
        "stage_equality": equality,
        "parent_checker": checker,
        "stage_timing": stage_timing,
        "parent_timing": parent_timing,
        "rotations": rotations,
        "decision": "PROMOTE" if promote else "NO_GO",
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
