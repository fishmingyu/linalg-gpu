"""E776: cluster8 ownership screen for the n1024 B32 chase."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import submission as sub
from reference import check_implementation
from research.e757_block_secular_cluster_repair import setup


OUTPUT = ROOT / "results/e776_e549_cluster8.json"
NAME = "e776_band32_n1024_cluster8_quad"


def cluster8_source():
    source = (
        sub._e184_n512_cluster2_source()
        .replace("constexpr int n = 512;", "constexpr int n = 1024;")
        .replace("constexpr int max_blocks = 16;", "constexpr int max_blocks = 32;")
        .replace("__cluster_dims__(2, 1, 1)", "__cluster_dims__(8, 1, 1)")
        .replace("const int batch = blockIdx.x >> 1;", "const int batch = blockIdx.x / 8;")
        .replace("block += 2", "block += 8")
        .replace(sub._E184_N512_CLUSTER2_NAME, NAME)
    )
    marker = "        // Only rank 0 owns the prefix row/column.\n"
    if source.count(marker) != 1:
        raise RuntimeError("reflector-chain boundary changed")
    source = source.replace(marker, "        cluster.sync();\n\n" + marker, 1)
    source = source.replace(
        "__shared__ float left_projection[storage_band];",
        "__shared__ float left_projection[4][storage_band];",
    ).replace(
        "__shared__ float right_projection[storage_band];",
        "__shared__ float right_projection[4][storage_band];",
    ).replace(
        "__shared__ float scalar;", "__shared__ float scalar[4];"
    )
    header = "        for (int block = rank; block < block_count; block += 8) {"
    if source.count(header) != 1:
        raise RuntimeError("owned-block loop changed")
    start = source.index(header)
    end = source.rindex("        cluster.sync();")
    segment = source[start:end]
    segment = segment.replace(
        header,
        "        for (int block_wave = rank; block_wave < block_count; "
        "block_wave += (block_wave + 25 < block_count ? 32 : 8)) {\n"
        "            const bool quad = block_wave + 25 < block_count;\n"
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
    ).replace("if (warp == 0)", "if (local_warp == 0)")
    segment = segment.replace(
        "right_projection[", "right_projection[subgroup]["
    ).replace("left_projection[", "left_projection[subgroup][")
    segment = segment.replace(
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


@torch.no_grad()
def candidate(matrix, kernel):
    output = matrix.clone()
    reflectors = torch.empty(
        (matrix.shape[0], 1024, 32, 64),
        device=matrix.device,
        dtype=torch.float32,
    )
    kernel.launch(
        (matrix.shape[0] * 8, 1, 1),
        (1024, 1, 1),
        (output, reflectors),
    )
    return output, reflectors


def timed(call, repeats=12):
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    samples = []
    for _ in range(3):
        call()
    torch.cuda.synchronize()
    for _ in range(repeats):
        begin.record()
        call()
        end.record()
        end.synchronize()
        samples.append(begin.elapsed_time(end))
    return samples


@torch.no_grad()
def main():
    exact, native, dense, panels, band, *_ = setup()
    image = sub._fast_nvrtc_compile(cluster8_source(), NAME)
    kernel = sub.CUDAKernel(image, NAME)
    production_samples = timed(
        lambda: sub._e549_band32_to_tridiagonal_n1024(band)
    )
    candidate_samples = timed(lambda: candidate(band, kernel))
    production_median = float(torch.tensor(production_samples).median())
    candidate_median = float(torch.tensor(candidate_samples).median())

    reduced, reflectors = candidate(band, kernel)
    vectors, values = sub._e549_tridiag_solve1024(reduced)
    vectors = sub._e549_sparse_wy1024_replay(vectors, reflectors)
    identity = torch.eye(1024, device=band.device)
    for _ in range(2):
        vectors = vectors @ (
            1.5 * identity - 0.5 * (vectors.mT @ vectors)
        )
    values = (vectors * (band @ vectors)).sum(dim=1)
    values, order = values.sort(dim=1)
    vectors = torch.gather(
        vectors, 2, order[:, None, :].expand(-1, 1024, -1)
    )
    checked = check_implementation(band, (vectors, values))
    result = {
        "experiment": "E776 E549 n1024 cluster8 ownership",
        "batch": int(band.shape[0]),
        "production_median_ms": production_median,
        "candidate_median_ms": candidate_median,
        "saving_ms": production_median - candidate_median,
        "speedup": production_median / candidate_median,
        "checker": list(checked),
        "decision": (
            "ADVANCE_PARENT"
            if checked[0] and candidate_median < 0.98 * production_median
            else "NO_GO"
        ),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
