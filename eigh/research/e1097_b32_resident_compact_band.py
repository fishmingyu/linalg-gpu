"""E1097: keep the complete n1024 B32 chase state resident in cluster DSM."""

from __future__ import annotations

from contextlib import contextmanager
import functools
import hashlib
import json
from pathlib import Path

import torch

import submission as sub
from reference import check_implementation
from research import e1057_b32_publish_barrier as harness
from research import e929_mixed1024_wavefront_b32 as route


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "ef2d9471f2f9927546def89e3329c0f24fd4776b8952f97c7c71d318e2f0f5b7"
OUTPUT = ROOT / "results/e1097_b32_resident_compact_band.json"
NAME = "e1097_b32_n1024_resident_compact_band"
ORIGINAL = sub._e549_band32_to_tridiagonal_n1024


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def candidate_source():
    source = (
        sub._e184_n512_cluster2_source()
        .replace("constexpr int n = 512;", "constexpr int n = 1024;")
        .replace("constexpr int max_blocks = 16;", "constexpr int max_blocks = 32;")
        .replace("__cluster_dims__(2, 1, 1)", "__cluster_dims__(4, 1, 1)")
        .replace("const int batch = blockIdx.x >> 1;", "const int batch = blockIdx.x >> 2;")
        .replace("block += 2", "block += 4")
        .replace(sub._E184_N512_CLUSTER2_NAME, NAME)
    )
    marker = "        // Only rank 0 owns the prefix row/column.\n"
    if source.count(marker) != 1:
        raise RuntimeError("chain/update boundary changed")
    source = source.replace(marker, "        cluster.sync();\n\n" + marker, 1)

    struct = r'''
struct ResidentBand {
    static constexpr int N = 1024;
    static constexpr int RADIUS = 64;
    static constexpr int PITCH = 2 * RADIUS + 1;
    float* p0; float* p1; float* p2; float* p3;
    long long base;
    __device__ __forceinline__ float* ptr(long long index) const {
        index -= base;
        const int row = (int)(index >> 10);
        const int column = (int)(index - ((long long)row << 10));
        const int owner = row & 3;
        float* pointer = owner == 0 ? p0 : (owner == 1 ? p1 : (owner == 2 ? p2 : p3));
        return pointer + (row >> 2) * PITCH + column - row + RADIUS;
    }
    __device__ __forceinline__ float& operator[](long long index) const {
        return *ptr(index);
    }
};
'''
    namespace = "namespace cg = cooperative_groups;\n"
    if source.count(namespace) != 1:
        raise RuntimeError("cluster namespace changed")
    source = source.replace(namespace, namespace + struct, 1)
    source = source.replace(
        "float* __restrict__ matrices,", "float* __restrict__ global_matrices,", 1
    )
    shared = "    __shared__ float scalar;\n"
    if source.count(shared) != 1:
        raise RuntimeError("shared anchor changed")
    source = source.replace(
        shared,
        shared + "    __shared__ float resident_band[256][129];\n",
        1,
    )
    outer = "    for (int output_column = 0; output_column < n - 2; ++output_column) {"
    if source.count(outer) != 1:
        raise RuntimeError("outer chase changed")
    initialization = r'''    for (int index = tid; index < 256 * 129; index += blockDim.x) {
        const int local_row = index / 129;
        const int offset = index - local_row * 129;
        const int row = (local_row << 2) + rank;
        const int column = row + offset - 64;
        resident_band[local_row][offset] =
            column >= 0 && column < n
            ? global_matrices[matrix_base + (long long)row * n + column]
            : 0.0f;
    }
    cluster.sync();
    ResidentBand matrices{
        cluster.map_shared_rank(&resident_band[0][0], 0),
        cluster.map_shared_rank(&resident_band[0][0], 1),
        cluster.map_shared_rank(&resident_band[0][0], 2),
        cluster.map_shared_rank(&resident_band[0][0], 3),
        matrix_base};

'''
    source = source.replace(outer, initialization + outer, 1)
    tail = "        cluster.sync();\n    }\n}\n"
    if not source.endswith(tail):
        raise RuntimeError("kernel tail changed")
    writeback = r'''        cluster.sync();
    }
    cluster.sync();
    for (int index = tid; index < 256 * 129; index += blockDim.x) {
        const int local_row = index / 129;
        const int offset = index - local_row * 129;
        const int row = (local_row << 2) + rank;
        const int column = row + offset - 64;
        if (column >= 0 && column < n)
            global_matrices[matrix_base + (long long)row * n + column] =
                resident_band[local_row][offset];
    }
}
'''
    return source[:-len(tail)] + writeback


@functools.cache
def kernel():
    return sub.CUDAKernel(sub._fast_nvrtc_compile(candidate_source(), NAME), NAME)


@torch.no_grad()
def chase(matrix):
    output = matrix.clone()
    reflectors = torch.empty((matrix.shape[0], 1024, 32, 64), device=matrix.device)
    kernel().launch((matrix.shape[0] * 4, 1, 1), (1024, 1, 1), (output, reflectors))
    return output, reflectors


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


@torch.no_grad()
def main():
    if digest() != EXPECTED:
        raise RuntimeError(digest())
    matrix = harness.matrix_for()
    band = route.common_band(matrix)
    reference = ORIGINAL(band)
    trial = chase(band)
    equality = {
        "matrix": bool(torch.equal(reference[0], trial[0])),
        "reflectors": bool(torch.equal(reference[1], trial[1])),
        "matrix_max_abs": float((reference[0] - trial[0]).abs().amax()),
        "reflectors_max_abs": float((reference[1] - trial[1]).abs().amax()),
        "matrix_nonfinite": int((~torch.isfinite(trial[0])).sum()),
        "reflectors_nonfinite": int((~torch.isfinite(trial[1])).sum()),
    }
    stage = harness.paired(lambda: ORIGINAL(band), lambda: chase(band), 20)
    checker = None
    parent_timing = None
    if equality["matrix"] and equality["reflectors"]:
        output = parent(matrix, True)
        checker = list(check_implementation(matrix, output)); del output
        if checker[0] and stage["paired_saving_median_ms"] >= 0.10:
            parent_timing = harness.paired(
                lambda: parent(matrix, False), lambda: parent(matrix, True), 20
            )
    result = {
        "experiment": "E1097 B32 n1024 resident compact-band DSM",
        "submission_sha256": EXPECTED,
        "equality": equality,
        "stage_timing": stage,
        "parent_checker": checker,
        "parent_timing": parent_timing,
        "submission_sha256_at_finish": digest(),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
