"""E1700: overlap diagonal and cross-tile B32 update phases.

After both 32x32 tiles are resident, their projection reductions are
independent.  Split the local consumer warps between diagonal A_kk work and
the neighboring A_{k+1,k} work, share the two synchronization points, then
split the warps evenly for the disjoint stores.  The final block retains the
production path.  Every row keeps the original one-warp FP32 reduction tree.
"""

from __future__ import annotations

from contextlib import contextmanager
import functools
import hashlib
import json
from pathlib import Path

import torch

import submission as sub
from reference import check_implementation
from research import e1670_b32_reader_scoped_acquire as base
from research.e1661_b32_prefix_producer_overlap import difference


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "3038f555e1a1dadd3de30b842d93af3f47249cb66e3183c5ec0519f3b08534b3"
OUTPUT = ROOT / "results/e1700_b32_concurrent_diag_cross.json"
NAME = "e1700_b32_concurrent_diag_cross"
ORIGINAL = sub._e549_band32_to_tridiagonal_n1024


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def candidate_source():
    source = sub._e1208_b32_main_source().replace(
        sub._E1208_B32_MAIN_NAME, NAME, 1
    )
    declaration = '''    __shared__ float right_projection[4][storage_band];
    __shared__ float scalar[4];'''
    declaration_new = '''    __shared__ float right_projection[4][storage_band];
    __shared__ float diagonal_projection[4][storage_band];
    __shared__ float scalar[4];
    __shared__ float diagonal_scalar_shared[4];'''
    if source.count(declaration) != 1:
        raise RuntimeError("E1700 shared declaration changed")
    source = source.replace(declaration, declaration_new, 1)

    phase_start = source.index("        for (int phase = 0; phase < 6; ++phase)")
    start_anchor = '''            if (block + 1 < block_count) {
                asm volatile("cp.async.wait_group 1;" ::: "memory");'''
    start = source.index(start_anchor, phase_start)
    close_marker = "\n        }\n        if (!diamond_first) cluster.sync();"
    close = source.index(close_marker, start)
    replacement = r'''            asm volatile(
                "cp.async.wait_group 0;" ::: "memory");
            __syncthreads();

            if (block + 1 >= block_count) {
                // Preserve production's all-warp final diagonal block.
                for (int row = local_warp; row < length; row += local_warps) {
                    float dot = 0.0f;
                    for (int j = lane; j < length; j += 32) {
                        const float tile_value =
                            diagonal_tile[subgroup][row > j ? row : j]
                                                   [row > j ? j : row];
                        dot += tile_value * vectors[block][j];
                    }
                    dot = warp_sum(dot);
                    if (lane == 0) right_projection[subgroup][row] = dot;
                }
                __syncthreads();
                if (local_warp == 0) {
                    float projection = 0.0f;
                    if (lane < length)
                        projection += vectors[block][lane]
                            * right_projection[subgroup][lane];
                    projection = warp_sum(projection);
                    if (lane == 0) scalar[subgroup] = projection;
                }
                __syncthreads();
                const float diagonal_scalar = scalar[subgroup];
                for (int row = local_warp; row < length; row += local_warps) {
                    const float u_row = vectors[block][row];
                    const float w_row = 2.0f
                        * (right_projection[subgroup][row]
                           - u_row * diagonal_scalar);
                    for (int j = lane; j < length; j += 32) {
                        const float w_j = 2.0f
                            * (right_projection[subgroup][j]
                               - vectors[block][j] * diagonal_scalar);
                        const float tile_value =
                            diagonal_tile[subgroup][row > j ? row : j]
                                                   [row > j ? j : row];
                        matrices[matrix_base
                            + (long long)(support_start + row) * n
                            + support_start + j]
                            = tile_value
                            - (w_row * vectors[block][j] + u_row * w_j);
                    }
                }
                const int tail_start = support_start + length;
                if (tail_start < n) {
                    if (local_warp == 0) {
                        float dot = 0.0f;
                        for (int j = lane; j < length; j += 32)
                            dot += matrices[matrix_base
                                + (long long)tail_start * n
                                + support_start + j] * vectors[block][j];
                        dot = warp_sum(dot);
                        dot = __shfl_sync(0xffffffffu, dot, 0);
                        for (int j = lane; j < length; j += 32) {
                            const float updated = matrices[matrix_base
                                + (long long)tail_start * n
                                + support_start + j]
                                - 2.0f * dot * vectors[block][j];
                            matrices[matrix_base
                                + (long long)tail_start * n
                                + support_start + j] = updated;
                        }
                    }
                    __syncthreads();
                }
                if (diamond_first) {
                    __syncthreads();
                    __threadfence();
                    __syncthreads();
                    if (local_warp == 0 && lane == 0)
                        atomicExch((int*)&ready0[block], epoch + 1);
                }
                continue;
            }

            const int next_start = support_start + bandwidth;
            const int next_length = min(bandwidth, n - next_start);
            const int diagonal_warps = (local_warps + 2) / 3;
            const int cross_warp = local_warp - diagonal_warps;
            const int cross_warps = local_warps - diagonal_warps;

            // Independent diagonal and cross projections share one barrier.
            if (local_warp < diagonal_warps) {
                for (int row = local_warp; row < length;
                     row += diagonal_warps) {
                    float dot = 0.0f;
                    for (int j = lane; j < length; j += 32) {
                        const float tile_value =
                            diagonal_tile[subgroup][row > j ? row : j]
                                                   [row > j ? j : row];
                        dot += tile_value * vectors[block][j];
                    }
                    dot = warp_sum(dot);
                    if (lane == 0) diagonal_projection[subgroup][row] = dot;
                }
            } else {
                for (int row = cross_warp; row < length; row += cross_warps) {
                    float dot = 0.0f;
                    for (int j = lane; j < next_length; j += 32)
                        dot += lower_tile[subgroup][j][row]
                            * vectors[block + 1][j];
                    dot = warp_sum(dot);
                    if (lane == 0) right_projection[subgroup][row] = dot;
                }
                for (int row = cross_warp; row < next_length;
                     row += cross_warps) {
                    float dot = 0.0f;
                    for (int j = lane; j < length; j += 32)
                        dot += lower_tile[subgroup][row][j]
                            * vectors[block][j];
                    dot = warp_sum(dot);
                    if (lane == 0) left_projection[subgroup][row] = dot;
                }
            }
            __syncthreads();

            if (local_warp == 0) {
                float projection = 0.0f;
                if (lane < length)
                    projection += vectors[block][lane]
                        * diagonal_projection[subgroup][lane];
                projection = warp_sum(projection);
                if (lane == 0) diagonal_scalar_shared[subgroup] = projection;
            } else if (local_warp == diagonal_warps) {
                float cross = 0.0f;
                if (lane < length)
                    cross += vectors[block][lane]
                        * right_projection[subgroup][lane];
                cross = warp_sum(cross);
                if (lane == 0) scalar[subgroup] = cross;
            }
            __syncthreads();

            const float diagonal_scalar = diagonal_scalar_shared[subgroup];
            const float cross_scalar = scalar[subgroup];
            const int update_half = local_warps >> 1;
            if (local_warp < update_half) {
                for (int row = local_warp; row < length; row += update_half) {
                    const float u_row = vectors[block][row];
                    const float w_row = 2.0f
                        * (diagonal_projection[subgroup][row]
                           - u_row * diagonal_scalar);
                    for (int j = lane; j < length; j += 32) {
                        const float w_j = 2.0f
                            * (diagonal_projection[subgroup][j]
                               - vectors[block][j] * diagonal_scalar);
                        const float tile_value =
                            diagonal_tile[subgroup][row > j ? row : j]
                                                   [row > j ? j : row];
                        matrices[matrix_base
                            + (long long)(support_start + row) * n
                            + support_start + j]
                            = tile_value
                            - (w_row * vectors[block][j] + u_row * w_j);
                    }
                }
            } else {
                const int update_warp = local_warp - update_half;
                const int update_warps = local_warps - update_half;
                for (int row = update_warp; row < next_length;
                     row += update_warps) {
                    for (int j = lane; j < length; j += 32) {
                        const float updated = lower_tile[subgroup][row][j]
                            - 2.0f * left_projection[subgroup][row]
                                * vectors[block][j]
                            - 2.0f * vectors[block + 1][row]
                                * right_projection[subgroup][j]
                            + 4.0f * vectors[block + 1][row] * cross_scalar
                                * vectors[block][j];
                        matrices[matrix_base
                            + (long long)(next_start + row) * n
                            + support_start + j] = updated;
                    }
                }
            }
            __syncthreads();
            if (diamond_first) {
                __threadfence();
                __syncthreads();
                if (local_warp == 0 && lane == 0)
                    atomicExch((int*)&ready0[block], epoch + 1);
            }'''
    source = source[:start] + replacement + source[close:]
    return source


@functools.cache
def kernel():
    return sub.CUDAKernel(sub._fast_nvrtc_compile(candidate_source(), NAME), NAME)


def storage(matrix):
    return torch.empty(
        (matrix.shape[0], 1024, 32, 64), device=matrix.device,
        dtype=torch.float32,
    )


@torch.no_grad()
def chase(matrix, candidate):
    reflectors = storage(matrix)
    (kernel() if candidate else sub._e1208_b32_main_kernel()).launch(
        (matrix.shape[0] * 4, 1, 1), (1024, 1, 1), (matrix, reflectors)
    )
    tiles = (1024 - sub._E1208_B32_BOUNDARY + 31) // 32
    sub._e1208_b32_mirror_kernel().launch(
        (matrix.shape[0], tiles, tiles), (32, 8, 1),
        (matrix, matrix.shape[0]),
    )
    sub._e1208_b32_tail_kernel().launch(
        (matrix.shape[0] * 4, 1, 1), (1024, 1, 1), (matrix, reflectors)
    )
    return matrix, reflectors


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
    band = base.assets.common_band()
    reference = chase(band.clone(), False)
    trial = chase(band.clone(), True)
    torch.cuda.synchronize()
    equality = difference(reference, trial)
    stage_ab = None
    parent_checker = parent_ab = None
    if equality["matrix_bitwise"] and equality["reflectors_bitwise"]:
        stage_ab = base.paired(
            lambda: chase(band.clone(), False),
            lambda: chase(band.clone(), True),
            pairs=32,
        )
        if stage_ab["paired_saving_median_ms"] >= 0.08:
            data = base.matrix_for()
            parent_checker = list(check_implementation(data, parent(data, True)))
            if parent_checker[0]:
                parent_ab = base.paired(
                    lambda: parent(data, False),
                    lambda: parent(data, True),
                    pairs=32,
                )
    result = {
        "experiment": "E1700 B32 concurrent diagonal/cross update",
        "submission_sha256": digest(),
        "default_queue_only": True,
        "equality": equality,
        "stage_ab": stage_ab,
        "parent_checker": parent_checker,
        "parent_ab": parent_ab,
        "decision": (
            "CONTINUE"
            if parent_ab is not None
            and parent_ab["paired_saving_median_ms"] >= 0.08
            else "NO_GO"
        ),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
