"""Screen a cluster8/single-wave spatial schedule for the n1024 B32 chase."""

from __future__ import annotations

import functools
import hashlib
import json
from pathlib import Path
import statistics

import torch

import submission as sub
from reference import generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.bw476_e549_chase_quad import common_band, exact_mask
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
EXPECTED_HASH = "0517c9ba33252b7d3168caa327523dfbd351e91c1a4590362ac2bab493a7deb5"
NAME = "e707_e549_band32_n1024_cluster8_quad"
ORIGINAL = sub._e549_band32_to_tridiagonal_n1024


def source_hash():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def candidate_source():
    source = (
        sub._e184_n512_cluster2_source()
        .replace("constexpr int n = 512;", "constexpr int n = 1024;")
        .replace("constexpr int max_blocks = 16;", "constexpr int max_blocks = 32;")
        .replace("__cluster_dims__(2, 1, 1)", "__cluster_dims__(8, 1, 1)")
        .replace("const int batch = blockIdx.x >> 1;", "const int batch = blockIdx.x >> 3;")
        .replace("block += 2", "block += 8")
        .replace(sub._E184_N512_CLUSTER2_NAME, NAME)
    )
    marker = "        // Only rank 0 owns the prefix row/column.\n"
    if source.count(marker) != 1:
        raise RuntimeError("reflector/update marker changed")
    source = source.replace(marker, "        cluster.sync();\n\n" + marker, 1)
    source = source.replace(
        "__shared__ float left_projection[storage_band];",
        "__shared__ float left_projection[4][storage_band];",
    ).replace(
        "__shared__ float right_projection[storage_band];",
        "__shared__ float right_projection[4][storage_band];",
    ).replace(
        "__shared__ float scalar;",
        "__shared__ float scalar[4];",
    )
    header = "        for (int block = rank; block < block_count; block += 8) {"
    if source.count(header) != 1:
        raise RuntimeError("owned block loop changed")
    start = source.index(header)
    end = source.rindex("        cluster.sync();")
    segment = source[start:end]
    segment = segment.replace(
        header,
        "        for (int block_wave = rank; block_wave < block_count; "
        "block_wave += (block_wave + 24 < block_count ? 32 : 8)) {\n"
        "            const bool quad = block_wave + 24 < block_count;\n"
        "            const int subgroup = quad ? (warp >> 3) : 0;\n"
        "            const int local_warp = quad ? (warp & 7) : warp;\n"
        "            const int local_warps = quad ? 8 : warps;\n"
        "            const int block = block_wave + subgroup * 8;",
    )
    segment = segment.replace(
        "for (int row = warp; row < length; row += warps)",
        "for (int row = local_warp; row < length; row += local_warps)",
    ).replace(
        "for (int row = warp; row < next_length; row += warps)",
        "for (int row = local_warp; row < next_length; row += local_warps)",
    ).replace(
        "if (warp == 0)", "if (local_warp == 0)"
    ).replace(
        "right_projection[", "right_projection[subgroup]["
    ).replace(
        "left_projection[", "left_projection[subgroup]["
    ).replace(
        "if (lane == 0) scalar = projection;",
        "if (lane == 0) scalar[subgroup] = projection;",
    ).replace(
        "const float diagonal_scalar = scalar;",
        "const float diagonal_scalar = scalar[subgroup];",
    ).replace(
        "if (lane == 0) scalar = cross;",
        "if (lane == 0) scalar[subgroup] = cross;",
    ).replace(
        "const float cross_scalar = scalar;",
        "const float cross_scalar = scalar[subgroup];",
    )
    return source[:start] + segment + source[end:]


@functools.cache
def kernel():
    return sub.CUDAKernel(sub._fast_nvrtc_compile(candidate_source(), NAME), NAME)


@torch.no_grad()
def candidate(matrix):
    output = matrix.clone()
    reflectors = torch.empty(
        (matrix.shape[0], 1024, 32, 64), device=matrix.device, dtype=torch.float32
    )
    kernel().launch(
        (matrix.shape[0] * 8, 1, 1), (1024, 1, 1), (output, reflectors)
    )
    return output, reflectors


def elapsed(function):
    clear_l2_cache()
    begin, end = torch.cuda.Event(True), torch.cuda.Event(True)
    begin.record(); output = function(); end.record(); end.synchronize()
    del output
    return float(begin.elapsed_time(end))


def paired(old, new, pairs=24):
    old(); new(); new(); old(); torch.cuda.synchronize()
    a, b, savings = [], [], []
    for index in range(pairs):
        order = ((False, old), (True, new))
        if index & 1:
            order = tuple(reversed(order))
        row = {}
        for label, function in order:
            row[label] = elapsed(function)
        a.append(row[False]); b.append(row[True]); savings.append(row[False]-row[True])
        print(index, a[-1], b[-1], savings[-1], flush=True)
    return {
        "production_median_ms": statistics.median(a),
        "candidate_median_ms": statistics.median(b),
        "saving_median_ms": statistics.median(savings),
        "wins": sum(value > 0 for value in savings),
        "production_samples": a, "candidate_samples": b, "savings": savings,
    }


@torch.no_grad()
def main():
    if source_hash() != EXPECTED_HASH:
        raise RuntimeError(source_hash())
    matrix = generate_input(60, 1024, 2, benchmark_input_seed(770002), "mixed")
    exact = matrix[exact_mask(matrix)].contiguous()
    band, native = common_band(exact)
    old = ORIGINAL(band)
    new = candidate(band)
    torch.cuda.synchronize()
    difference = {
        "tridiagonal_bitwise": bool(torch.equal(old[0], new[0])),
        "reflectors_bitwise": bool(torch.equal(old[1], new[1])),
        "tridiagonal_max_abs": float((old[0]-new[0]).abs().amax().item()),
        "reflectors_max_abs": float((old[1]-new[1]).abs().amax().item()),
    }
    timing = paired(lambda: ORIGINAL(band), lambda: candidate(band))
    result = {
        "experiment": "E707 n1024 cluster8 quad B32 chase",
        "source_hash": source_hash(), "exact_count": exact.shape[0],
        "native_count": int(native.sum().item()), "difference": difference,
        "stage24": timing,
        "decision": "EXPAND" if all((difference["tridiagonal_bitwise"],
            difference["reflectors_bitwise"], timing["saving_median_ms"] >= 2.0,
            timing["wins"] >= 20)) else "NO_GO",
    }
    print(json.dumps(result, indent=2), flush=True)
    (ROOT / "results/e707_e549_cluster8_quad.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
