"""E1054: adjacent-column B32 DSM-ready diamond component.

This is deliberately a two-column component, not a submission candidate.
It preserves the production 32x32 diagonal/cross-tile arithmetic.  For column
62 every rank updates the first sixteen spatial blocks, then ranks 1--3 own
the far updates while rank 0 constructs column 63 as soon as the required
``(column 62, block + 1)`` update publishes a DSM ready flag.  All ranks join
once, reload rank-0's reflectors, and apply the unchanged column-63 update.

The experiment answers the only useful first question for a full persistent
diamond: does legal producer/consumer overlap beat the production pair after
ready fences and reflector multicast are included?
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import statistics

import torch

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research import e1006c_e549_adjacent2_panel as old_component
from research import e929_mixed1024_wavefront_b32 as route
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "ae51f0061916b5f75117e5a2ffd61064dbdcf5b791d0e93905b0dab5f07adada"
OUTPUT = ROOT / "results/e1054_b32_pair_diamond.json"
NAME = "e1054_b32_pair62_64_dsm_diamond"
START, END = 62, 64


def source_hash():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def generated_source():
    source, name = old_component.generated_source()
    return source, name


BASE_SOURCE, BASE_NAME = generated_source()


def range_source(start, end, name):
    source = BASE_SOURCE.replace(BASE_NAME, name, 1)
    old = "    for (int output_column = 0; output_column < n - 2; ++output_column) {"
    new = f"    for (int output_column = {start}; output_column < {end}; ++output_column) {{"
    if source.count(old) != 1:
        raise RuntimeError("output-column loop anchor changed")
    return source.replace(old, new, 1)


def candidate_source():
    source = range_source(START, END, NAME)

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

    chain_begin = source.index(
        "        // Generate v_0 directly from the target band column.\n"
    )
    chain_edge = "        cluster.sync();\n\n        // Only rank 0 owns the prefix row/column.\n"
    chain_end = source.index(chain_edge, chain_begin)
    chain = source[chain_begin:chain_end]
    block_loop = "        for (int block = 1; block < block_count; ++block) {"
    wait = block_loop + """
            // The next-column reflector b is legal after the preceding
            // column has published spatial update b+1.  The last reflector
            // uses the last existing predecessor block.
            const int dependency = min(block + 1, 29);
            if (tid == 0) {
                while (atomicAdd((int*)&ready0[dependency], 0) == 0)
                    __nanosleep(64);
            }
            __syncthreads();"""
    if chain.count(block_loop) != 1:
        raise RuntimeError("chain loop anchor changed")
    waited_chain = chain.replace(block_loop, wait, 1)

    replacement = """        if (output_column == 62) {
""" + chain + """            // Production requires a converged reflector
            // chain before any column-62 tile update begins.
            cluster.sync();
        } else {
            // v0 also needs the two-block lookahead from column 62.
            if (rank == 0) {
                if (tid == 0) {
                    while (atomicAdd((int*)&ready0[1], 0) == 0)
                        __nanosleep(64);
                }
                __syncthreads();
""" + waited_chain + """            }

            // Consumers finish column 62 while rank 0 walks the dependent
            // reflector chain.  This is the sole pair-level convergence.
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
    new_header = """        // Four explicit phases retain the production 8-warp tile body.
        // Column 62 releases rank 0 after the first 16 blocks; the other
        // three ranks redistribute blocks 16:30.  Column 63 uses all ranks.
        for (int phase = 0; phase < 4; ++phase) {
            bool active = false;
            bool quad = false;
            int block_base = 0;
            if (output_column == 62) {
                if (phase == 0) {
                    active = true;
                    quad = true;
                    block_base = rank;
                } else if (phase == 1 && rank > 0) {
                    active = true;
                    quad = true;
                    block_base = 16 + (rank - 1) * 4;
                } else if (phase == 2 && (rank == 1 || rank == 2)) {
                    active = true;
                    block_base = 27 + rank;
                }
            } else {
                if (phase == 0) {
                    active = true;
                    quad = true;
                    block_base = rank;
                } else if (phase == 1 && rank < 3) {
                    active = true;
                    quad = true;
                    block_base = 16 + rank * 4;
                } else if (phase == 2 && rank == 3) {
                    active = true;
                    block_base = 28;
                } else if (phase == 3 && rank == 3) {
                    active = true;
                    block_base = 29;
                }
            }
            if (!active) continue;
            const int subgroup = quad ? (warp >> 3) : 0;
            const int local_warp = quad ? (warp & 7) : warp;
            const int local_warps = quad ? 8 : warps;
            const int block = quad
                ? (phase == 0 ? block_base + subgroup * 4
                              : block_base + subgroup)
                : block_base;"""
    if source.count(old_header) != 1:
        raise RuntimeError("owned update schedule anchor changed")
    source = source.replace(old_header, new_header, 1)

    publish = """                if (output_column == 62) {
                    __syncthreads();
                    __threadfence();
                    __syncthreads();
                    if (local_warp == 0 && lane == 0)
                        atomicExch((int*)&ready0[block], 1);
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

    # The final CTA barrier in the normal cross-tile path is the safe point
    # at which every writer can fence and publish this spatial block.
    loop_end = """            __syncthreads();
        }
        cluster.sync();
    }
}"""
    loop_end_new = """            __syncthreads();
            if (output_column == 62) {
                __threadfence();
                __syncthreads();
                if (local_warp == 0 && lane == 0)
                    atomicExch((int*)&ready0[block], 1);
                __syncthreads();
            }
        }
        if (output_column == 63) cluster.sync();
    }
}"""
    if source.count(loop_end) != 1:
        raise RuntimeError("final publish/convergence anchor changed")
    return source.replace(loop_end, loop_end_new, 1)


@sub.memo(maxsize=8)
def kernel(kind):
    if kind == "candidate":
        name, source = NAME, candidate_source()
    else:
        start, end = {
            "prefix": (0, START),
            "pair": (START, END),
            "suffix": (END, 1022),
        }[kind]
        name = f"e1054_b32_{kind}_{start}_{end}"
        source = range_source(start, end, name)
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source, name), name)


def reflector_storage(matrix):
    return torch.empty(
        (matrix.shape[0], 1024, 32, 64),
        device=matrix.device,
        dtype=torch.float32,
    )


def launch(matrix, reflectors, kind):
    kernel(kind).launch(
        (matrix.shape[0] * 4, 1, 1),
        (1024, 1, 1),
        (matrix, reflectors),
    )
    return matrix, reflectors


@torch.no_grad()
def run(checkpoint, reflectors, kind):
    matrix = checkpoint.clone()
    return launch(matrix, reflectors, kind)


def active_reflectors(reflectors):
    chunks = []
    for column in (START, START + 1):
        blocks = (1024 - column - 2 + 31) // 32
        chunks.append(reflectors[:, column, :blocks, :32].flatten())
    return torch.cat(chunks)


def difference(a, b):
    delta = (a - b).abs()
    return {
        "bitwise": bool(torch.equal(a, b)),
        "max_abs": float(delta.amax().item()),
        "different": int(torch.count_nonzero(a != b).item()),
    }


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


def paired(checkpoint, pairs=20):
    prod_buffers = [checkpoint.clone() for _ in range(pairs)]
    trial_buffers = [checkpoint.clone() for _ in range(pairs)]
    prod_reflectors = reflector_storage(checkpoint)
    trial_reflectors = reflector_storage(checkpoint)
    samples = {"production": [], "candidate": []}
    savings = []
    for index in range(pairs):
        arms = (
            ("production", lambda i=index: launch(prod_buffers[i], prod_reflectors, "pair")),
            ("candidate", lambda i=index: launch(trial_buffers[i], trial_reflectors, "candidate")),
        )
        if index & 1:
            arms = tuple(reversed(arms))
        row = {}
        for label, function in arms:
            row[label] = elapsed(function)
            samples[label].append(row[label])
        savings.append(row["production"] - row["candidate"])
    return {
        "production_median_ms": statistics.median(samples["production"]),
        "candidate_median_ms": statistics.median(samples["candidate"]),
        "paired_saving_median_ms": statistics.median(savings),
        "wins": sum(value > 0 for value in savings),
        "pairs": pairs,
        "samples_ms": samples,
        "paired_savings_ms": savings,
    }


@torch.no_grad()
def common_band():
    data = generate_input(
        60, 1024, 2, benchmark_input_seed(770002), "mixed"
    )
    return data, route.common_band(data)


@torch.no_grad()
def finish(matrix, reflectors):
    launch(matrix, reflectors, "suffix")
    vectors, values = sub._e549_tridiag_solve1024(matrix)
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("high")
    try:
        vectors = sub._e549_sparse_wy1024_replay(vectors, reflectors)
        for _ in range(2):
            gram = vectors.mT @ vectors
            gram.mul_(-0.5)
            gram.diagonal(dim1=-2, dim2=-1).add_(1.5)
            vectors = vectors @ gram
    finally:
        torch.set_float32_matmul_precision(previous)
    return vectors, values


@torch.no_grad()
def main():
    digest = source_hash()
    if digest != EXPECTED:
        raise RuntimeError(f"source drift: {digest}")
    if torch.cuda.current_stream() != torch.cuda.default_stream():
        raise RuntimeError("default CUDA queue required")

    data, band = common_band()
    reflectors = reflector_storage(band)
    checkpoint = band.clone()
    launch(checkpoint, reflectors, "prefix")
    checkpoint_reflectors = reflectors.clone()

    production_reflectors = checkpoint_reflectors.clone()
    production = checkpoint.clone()
    launch(production, production_reflectors, "pair")
    candidate_reflectors = checkpoint_reflectors.clone()
    candidate = checkpoint.clone()
    launch(candidate, candidate_reflectors, "candidate")
    torch.cuda.synchronize()

    correctness = {
        "matrix": difference(production, candidate),
        "active_reflectors": difference(
            active_reflectors(production_reflectors),
            active_reflectors(candidate_reflectors),
        ),
    }
    continuation = None
    if correctness["matrix"]["max_abs"] < 1.0e-3:
        output = finish(candidate, candidate_reflectors)
        continuation = list(check_implementation(band, output))
        del output

    timing = paired(checkpoint)
    fraction = timing["paired_saving_median_ms"] / max(
        timing["production_median_ms"], 1.0e-9
    )
    projection = fraction * 21.7
    result = {
        "experiment": "E1054 B32 adjacent pair DSM-ready diamond",
        "submission_sha256": digest,
        "band_batch": int(band.shape[0]),
        "correctness": correctness,
        "strict_continuation": continuation,
        "timing": timing,
        "optimistic_full_chase_projection_ms": projection,
        "decision": (
            "CONTINUE_FULL_DIAMOND"
            if correctness["matrix"]["bitwise"]
            and correctness["active_reflectors"]["bitwise"]
            and timing["paired_saving_median_ms"] > 0.0
            else "NO_GO_COMPONENT"
        ),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
