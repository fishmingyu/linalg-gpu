"""E1682: prefetch invariant update operands during scalar-only warp work."""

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
EXPECTED = "48ef40fc41ee5eb8101c4b693cc079a0bb7bb7e6770a0a0295e1145aedfa6198"
OUTPUT = ROOT / "results/e1682_b32_scalar_window_prefetch.json"
NAME = "e1682_b32_lower_main_scalar_window_prefetch"
ORIGINAL = sub._e549_band32_to_tridiagonal_n1024


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def candidate_source():
    source = sub._e1208_b32_main_source().replace(
        sub._E1208_B32_MAIN_NAME, NAME, 1
    )
    diagonal = '''            __syncthreads();
            if (local_warp == 0) {
                float projection = 0.0f;
                if (lane < length) {
                    projection += vectors[block][lane]
                        * right_projection[subgroup][lane];
                }
                if (lane + 32 < length) {
                    projection += vectors[block][lane + 32]
                        * right_projection[subgroup][lane + 32];
                }
                projection = warp_sum(projection);
                if (lane == 0) scalar[subgroup] = projection;
            }
            __syncthreads();
            const float diagonal_scalar = scalar[subgroup];
            for (int row = local_warp; row < length; row += local_warps) {
                const float u_row = vectors[block][row];
                const float w_row = 2.0f
                    * (right_projection[subgroup][row] - u_row * diagonal_scalar);
                for (int j = lane; j < length; j += 32) {
                    const float w_j = 2.0f
                        * (right_projection[subgroup][j]
                           - vectors[block][j] * diagonal_scalar);
                    const float tile_value =
                        diagonal_tile[subgroup][row > j ? row : j][row > j ? j : row];
                    matrices[matrix_base
                        + (long long)(support_start + row) * n
                        + support_start + j]
                        = tile_value
                        - (w_row * vectors[block][j] + u_row * w_j);
                }
            }'''
    diagonal_new = '''            __syncthreads();
            const float diagonal_u_column = lane < length
                ? vectors[block][lane] : 0.0f;
            const float diagonal_projection_column = lane < length
                ? right_projection[subgroup][lane] : 0.0f;
            if (local_warp == 0) {
                float projection = diagonal_u_column
                    * diagonal_projection_column;
                projection = warp_sum(projection);
                if (lane == 0) scalar[subgroup] = projection;
            }
            __syncthreads();
            const float diagonal_scalar = scalar[subgroup];
            const float diagonal_w_column = 2.0f
                * (diagonal_projection_column
                   - diagonal_u_column * diagonal_scalar);
            for (int row = local_warp; row < length; row += local_warps) {
                const float u_row = vectors[block][row];
                const float w_row = 2.0f
                    * (right_projection[subgroup][row] - u_row * diagonal_scalar);
                if (lane < length) {
                    const float tile_value =
                        diagonal_tile[subgroup]
                            [row > lane ? row : lane]
                            [row > lane ? lane : row];
                    matrices[matrix_base
                        + (long long)(support_start + row) * n
                        + support_start + lane]
                        = tile_value
                        - (w_row * diagonal_u_column
                           + u_row * diagonal_w_column);
                }
            }'''
    cross = '''            __syncthreads();
            if (local_warp == 0) {
                float cross = 0.0f;
                if (lane < length) {
                    cross += vectors[block][lane] * right_projection[subgroup][lane];
                }
                if (lane + 32 < length) {
                    cross += vectors[block][lane + 32]
                        * right_projection[subgroup][lane + 32];
                }
                cross = warp_sum(cross);
                if (lane == 0) scalar[subgroup] = cross;
            }
            __syncthreads();
            const float cross_scalar = scalar[subgroup];

            for (int row = local_warp; row < next_length; row += local_warps) {
                for (int j = lane; j < length; j += 32) {
                    const float updated =
                        lower_tile[subgroup][row][j]
                        - 2.0f * left_projection[subgroup][row] * vectors[block][j]
                        - 2.0f * vectors[block + 1][row] * right_projection[subgroup][j]
                        + 4.0f * vectors[block + 1][row] * cross_scalar
                            * vectors[block][j];
                    matrices[matrix_base
                        + (long long)(next_start + row) * n
                        + support_start + j] = updated;
                }
            }'''
    cross_new = '''            __syncthreads();
            const float cross_u_column = lane < length
                ? vectors[block][lane] : 0.0f;
            const float cross_right_column = lane < length
                ? right_projection[subgroup][lane] : 0.0f;
            if (local_warp == 0) {
                float cross = cross_u_column * cross_right_column;
                cross = warp_sum(cross);
                if (lane == 0) scalar[subgroup] = cross;
            }
            __syncthreads();
            const float cross_scalar = scalar[subgroup];

            for (int row = local_warp; row < next_length; row += local_warps) {
                if (lane < length) {
                    const float updated =
                        lower_tile[subgroup][row][lane]
                        - 2.0f * left_projection[subgroup][row]
                            * cross_u_column
                        - 2.0f * vectors[block + 1][row]
                            * cross_right_column
                        + 4.0f * vectors[block + 1][row] * cross_scalar
                            * cross_u_column;
                    matrices[matrix_base
                        + (long long)(next_start + row) * n
                        + support_start + lane] = updated;
                }
            }'''
    for old, new, label in (
        (diagonal, diagonal_new, "diagonal"),
        (cross, cross_new, "cross"),
    ):
        if source.count(old) != 1:
            raise RuntimeError(f"E1682 {label} anchor changed: {source.count(old)}")
        source = source.replace(old, new, 1)
    return source


@functools.cache
def kernel():
    source = candidate_source()
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source, NAME), NAME)


@torch.no_grad()
def chase(matrix, candidate):
    output = matrix
    reflectors = base.storage(matrix)
    (kernel() if candidate else sub._e1208_b32_main_kernel()).launch(
        (matrix.shape[0] * 4, 1, 1), (1024, 1, 1), (output, reflectors)
    )
    tiles = (1024 - sub._E1208_B32_BOUNDARY + 31) // 32
    sub._e1208_b32_mirror_kernel().launch(
        (matrix.shape[0], tiles, tiles), (32, 8, 1), (output, matrix.shape[0])
    )
    sub._e1208_b32_tail_kernel().launch(
        (matrix.shape[0] * 4, 1, 1), (1024, 1, 1), (output, reflectors)
    )
    return output, reflectors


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
    stage = checker = parent_ab = None
    if bool(torch.isfinite(trial[0]).all() and torch.isfinite(trial[1]).all()):
        data = base.matrix_for()
        output = parent(data, True)
        checker = list(check_implementation(data, output))
    if checker is not None and checker[0]:
        stage = base.paired(
            lambda: chase(band.clone(), False),
            lambda: chase(band.clone(), True),
        )
        if stage["paired_saving_median_ms"] >= 0.04:
            parent_ab = base.paired(
                lambda: parent(data, False),
                lambda: parent(data, True),
            )
    result = {
        "experiment": "E1682 B32 scalar-window prefetch",
        "submission_sha256": digest(),
        "default_queue_only": True,
        "equality": equality,
        "stage_ab": stage,
        "parent_checker": checker,
        "parent_ab": parent_ab,
        "decision": (
            "CONTINUE"
            if parent_ab is not None
            and parent_ab["paired_saving_median_ms"] >= 0.04
            else "NO_GO"
        ),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
