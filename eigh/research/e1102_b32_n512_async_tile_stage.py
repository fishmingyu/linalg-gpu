"""E1102: port warp-owned async diagonal/cross staging to the n512 chase."""

from __future__ import annotations

from contextlib import contextmanager
import functools
import hashlib
import json
from pathlib import Path

import torch

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.e1057_b32_publish_barrier import paired


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "ef2d9471f2f9927546def89e3329c0f24fd4776b8952f97c7c71d318e2f0f5b7"
OUTPUT = ROOT / "results/e1102_b32_n512_async_tile_stage.json"
NAME = "e1102_b32_n512_cluster8_async_tiles"
ORIGINAL = sub._e214_band32_to_tridiagonal_n512


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def candidate_source():
    source = sub._e214_n512_cluster8_source().replace(
        sub._E214_N512_CLUSTER8_NAME, NAME, 1
    )
    shared = "    __shared__ float scalar[2];"
    staged_shared = shared + r'''
    __shared__ float diagonal_tile[2][32][32];
    __shared__ float upper_tile[2][32][32];
    __shared__ float lower_tile[2][32][32];'''
    if source.count(shared) != 1:
        raise RuntimeError("shared anchor changed")
    source = source.replace(shared, staged_shared, 1)
    length = "            const int length = min(bandwidth, n - support_start);\n"
    prefetch = length + r'''
            const int tile_copies = paired ? 4 : 2;
            {
                #pragma unroll
                for (int q = 0; q < tile_copies; ++q) {
                    const int row = local_warp + q * local_warps;
                    if (row < length && lane < length) {
                        const int dst = __cvta_generic_to_shared(
                            &diagonal_tile[subgroup][row][lane]);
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
            if (block + 1 < block_count) {
                const int prefetch_next_start = support_start + bandwidth;
                const int prefetch_next_length =
                    min(bandwidth, n - prefetch_next_start);
                #pragma unroll
                for (int q = 0; q < tile_copies; ++q) {
                    const int row = local_warp + q * local_warps;
                    if (row < length && lane < prefetch_next_length) {
                        const int dst = __cvta_generic_to_shared(
                            &upper_tile[subgroup][row][lane]);
                        const float* src = matrices + matrix_base
                            + (long long)(support_start + row) * n
                            + prefetch_next_start + lane;
                        asm volatile(
                            "cp.async.ca.shared.global [%0], [%1], 4;"
                            :: "r"(dst), "l"(src));
                    }
                    if (row < prefetch_next_length && lane < length) {
                        const int dst = __cvta_generic_to_shared(
                            &lower_tile[subgroup][row][lane]);
                        const float* src = matrices + matrix_base
                            + (long long)(prefetch_next_start + row) * n
                            + support_start + lane;
                        asm volatile(
                            "cp.async.ca.shared.global [%0], [%1], 4;"
                            :: "r"(dst), "l"(src));
                    }
                }
                asm volatile("cp.async.commit_group;");
            }
            if (block + 1 < block_count)
                asm volatile("cp.async.wait_group 1;" ::: "memory");
            else
                asm volatile("cp.async.wait_group 0;" ::: "memory");
            __syncwarp();
'''
    start = source.index("        for (int block_wave =")
    end = source.rindex("        cluster.sync();")
    segment = source[start:end]
    if segment.count(length) != 1:
        raise RuntimeError(f"length anchor {segment.count(length)}")
    segment = segment.replace(length, prefetch, 1)
    direct_diag = r'''                    dot += matrices[matrix_base
                        + (long long)(support_start + row) * n
                        + support_start + j] * vectors[block][j];'''
    staged_diag = r'''                    const float tile_value =
                        diagonal_tile[subgroup][row][j];
                    dot += tile_value * vectors[block][j];'''
    if segment.count(direct_diag) != 1:
        raise RuntimeError("diagonal projection changed")
    segment = segment.replace(direct_diag, staged_diag, 1)
    direct_diag_update = r'''                    matrices[matrix_base
                        + (long long)(support_start + row) * n
                        + support_start + j]
                        -= w_row * vectors[block][j] + u_row * w_j;'''
    staged_diag_update = r'''                    const float tile_value =
                        diagonal_tile[subgroup][row][j];
                    matrices[matrix_base
                        + (long long)(support_start + row) * n
                        + support_start + j]
                        = tile_value
                        - (w_row * vectors[block][j] + u_row * w_j);'''
    if segment.count(direct_diag_update) != 1:
        raise RuntimeError("diagonal update changed")
    segment = segment.replace(direct_diag_update, staged_diag_update, 1)
    cross = "            // Both projections of the neighboring off-diagonal tile."
    if segment.count(cross) != 1:
        raise RuntimeError("cross anchor changed")
    segment = segment.replace(
        cross,
        '            asm volatile("cp.async.wait_group 0;" ::: "memory");\n'
        "            __syncwarp();\n\n" + cross,
        1,
    )
    upper_load = r'''                    dot += matrices[matrix_base
                        + (long long)(support_start + row) * n
                        + next_start + j] * vectors[block + 1][j];'''
    upper_staged = r'''                    const float tile_value =
                        upper_tile[subgroup][row][j];
                    dot += tile_value * vectors[block + 1][j];'''
    lower_load = r'''                    dot += matrices[matrix_base
                        + (long long)(next_start + row) * n
                        + support_start + j] * vectors[block][j];'''
    lower_staged = r'''                    const float tile_value =
                        lower_tile[subgroup][row][j];
                    dot += tile_value * vectors[block][j];'''
    if segment.count(upper_load) != 1 or segment.count(lower_load) != 1:
        raise RuntimeError("cross projection changed")
    segment = segment.replace(upper_load, upper_staged, 1).replace(lower_load, lower_staged, 1)
    upper_old = "const float updated = matrices[matrix_base\n                        + (long long)(support_start + row) * n\n                        + next_start + j]"
    lower_old = "const float updated = matrices[matrix_base\n                        + (long long)(next_start + row) * n\n                        + support_start + j]"
    if segment.count(upper_old) != 1 or segment.count(lower_old) != 1:
        raise RuntimeError("cross update changed")
    segment = segment.replace(
        upper_old, "const float updated = upper_tile[subgroup][row][j]", 1
    ).replace(
        lower_old, "const float updated = lower_tile[subgroup][row][j]", 1
    )
    return source[:start] + segment + source[end:]


@functools.cache
def kernel():
    return sub.CUDAKernel(sub._fast_nvrtc_compile(candidate_source(), NAME), NAME)


@torch.no_grad()
def chase(matrix):
    output = matrix.clone()
    reflectors = torch.empty((matrix.shape[0], 512, 16, 64), device=matrix.device)
    kernel().launch((matrix.shape[0] * 8, 1, 1), (512, 1, 1), (output, reflectors))
    return output, reflectors


@contextmanager
def patched(enabled):
    sub._e214_band32_to_tridiagonal_n512 = chase if enabled else ORIGINAL
    try:
        yield
    finally:
        sub._e214_band32_to_tridiagonal_n512 = ORIGINAL


@torch.no_grad()
def parent(data, enabled):
    with patched(enabled):
        return sub.custom_kernel(data)


@torch.no_grad()
def capture_band(data):
    captured = []
    def capture(matrix):
        captured.append(matrix.detach().clone())
        return ORIGINAL(matrix)
    sub._e214_band32_to_tridiagonal_n512 = capture
    try:
        output = sub.custom_kernel(data); del output
        torch.cuda.synchronize()
    finally:
        sub._e214_band32_to_tridiagonal_n512 = ORIGINAL
    if len(captured) != 1:
        raise RuntimeError(len(captured))
    return captured[0]


@torch.no_grad()
def main():
    if digest() != EXPECTED:
        raise RuntimeError(digest())
    data = generate_input(640, 512, 2, benchmark_input_seed(770001), "mixed")
    band = capture_band(data)
    reference = ORIGINAL(band); trial = chase(band)
    equality = {
        "band_shape": list(band.shape),
        "matrix": bool(torch.equal(reference[0], trial[0])),
        "reflectors": bool(torch.equal(reference[1], trial[1])),
        "matrix_max_abs": float((reference[0] - trial[0]).abs().amax()),
        "reflectors_max_abs": float((reference[1] - trial[1]).abs().amax()),
    }
    stage = paired(lambda: ORIGINAL(band), lambda: chase(band), 24)
    output = parent(data, True)
    checker = list(check_implementation(data, output)); del output
    parent_timing = None
    if equality["matrix"] and equality["reflectors"] and checker[0] and stage["paired_saving_median_ms"] >= 0.10:
        parent_timing = paired(
            lambda: parent(data, False), lambda: parent(data, True), 20
        )
    result = {
        "experiment": "E1102 n512 B32 warp-owned async tile staging",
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
