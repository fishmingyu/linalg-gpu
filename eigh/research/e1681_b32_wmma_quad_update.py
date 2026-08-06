"""E1681: TF32x3 WMMA quad-consumer update for the B32 chase.

For E1669 full quads, explicitly form 32x32 Householder matrices and apply
H*A*H and H_next*B*H with two rounds of four-warp WMMA products.  The scalar
tail and the reflector producer remain unchanged.  This deliberately trades
more regular tensor-core FLOPs for the projection/scalar/barrier chain that
NCU identifies as the current consumer critical path.
"""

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
from research import e1670_b32_reader_scoped_acquire as base
from research.e1661_b32_prefix_producer_overlap import difference
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "48ef40fc41ee5eb8101c4b693cc079a0bb7bb7e6770a0a0295e1145aedfa6198"
OUTPUT = ROOT / "results/e1681_b32_wmma_quad_update.json"
NAME = "e1681_b32_lower_main_wmma_quad_update"
ORIGINAL = sub._e549_band32_to_tridiagonal_n1024


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def candidate_source():
    source = sub._e1208_b32_main_source().replace(
        sub._E1208_B32_MAIN_NAME, NAME, 1
    )
    include = '''#include <cuda_runtime.h>
#include <cooperative_groups.h>'''
    include_new = '''#include <cuda_runtime.h>
#include <cooperative_groups.h>
#include <mma.h>
namespace wmma = nvcuda::wmma;'''
    if source.count(include) != 1:
        raise RuntimeError("E1681 include anchor changed")
    source = source.replace(include, include_new, 1)
    declaration = 'extern "C" __global__ __cluster_dims__(4, 1, 1) void '
    declaration_new = (
        'extern "C" __global__ __launch_bounds__(1024, 1) '
        '__cluster_dims__(4, 1, 1) void '
    )
    if source.count(declaration) != 1:
        raise RuntimeError("E1681 launch-bounds anchor changed")
    source = source.replace(declaration, declaration_new, 1)
    shared = '''    __shared__ float diagonal_tile[4][32][33];
    __shared__ float lower_tile[4][32][33];'''
    shared_new = '''    __shared__ float diagonal_tile[4][32][33];
    __shared__ float lower_tile[4][32][33];
    __shared__ __align__(16) float wmma_a[4][32][32];
    __shared__ __align__(16) float wmma_b[4][32][32];
    __shared__ __align__(16) float wmma_h0[4][32][32];
    __shared__ __align__(16) float wmma_h1[4][32][32];
    __shared__ __align__(16) float wmma_ta[4][32][32];
    __shared__ __align__(16) float wmma_tb[4][32][32];'''
    if source.count(shared) != 1:
        raise RuntimeError("E1681 shared anchor changed")
    source = source.replace(shared, shared_new, 1)

    anchor = '''            __syncthreads();

            // Diagonal tile H_k A_kk H_k.'''
    branch = r'''            __syncthreads();

            if (diamond_second && quad) {
                const int linear = local_warp * 32 + lane;
                const int wmma_next_length =
                    min(bandwidth, n - (support_start + bandwidth));
                for (int index = linear; index < 32 * 32; index += 8 * 32) {
                    const int row = index >> 5;
                    const int column = index & 31;
                    const float vr = vectors[block][row];
                    const float vc = vectors[block][column];
                    const float nr = vectors[block + 1][row];
                    const float nc = vectors[block + 1][column];
                    wmma_a[subgroup][row][column] =
                        diagonal_tile[subgroup]
                            [row > column ? row : column]
                            [row > column ? column : row];
                    wmma_b[subgroup][row][column] = row < wmma_next_length
                        ? lower_tile[subgroup][row][column] : 0.0f;
                    wmma_h0[subgroup][row][column] =
                        (row == column ? 1.0f : 0.0f) - 2.0f * vr * vc;
                    wmma_h1[subgroup][row][column] =
                        (row == column ? 1.0f : 0.0f) - 2.0f * nr * nc;
                }
                __syncthreads();

                const bool cross_product = local_warp >= 4;
                const int tile = local_warp & 3;
                const int tile_row = tile >> 1;
                const int tile_column = tile & 1;
                const float* left = cross_product
                    ? &wmma_h1[subgroup][0][0]
                    : &wmma_h0[subgroup][0][0];
                const float* right = cross_product
                    ? &wmma_b[subgroup][0][0]
                    : &wmma_a[subgroup][0][0];
                float* temporary = cross_product
                    ? &wmma_tb[subgroup][0][0]
                    : &wmma_ta[subgroup][0][0];
                wmma::fragment<wmma::accumulator, 16, 16, 8, float> acc;
                wmma::fill_fragment(acc, 0.0f);
                #pragma unroll
                for (int k = 0; k < 32; k += 8) {
                    wmma::fragment<wmma::matrix_a, 16, 16, 8,
                        wmma::precision::tf32, wmma::row_major> ah, am, al;
                    wmma::fragment<wmma::matrix_b, 16, 16, 8,
                        wmma::precision::tf32, wmma::row_major> bh, bm, bl;
                    wmma::load_matrix_sync(
                        ah, left + tile_row * 16 * 32 + k, 32);
                    wmma::load_matrix_sync(
                        bh, right + k * 32 + tile_column * 16, 32);
                    #pragma unroll
                    for (int item = 0; item < ah.num_elements; ++item) {
                        const float value = ah.x[item];
                        const float high = wmma::__float_to_tf32(value);
                        const float middle =
                            wmma::__float_to_tf32(value - high);
                        ah.x[item] = high;
                        am.x[item] = middle;
                        al.x[item] =
                            wmma::__float_to_tf32(value - high - middle);
                    }
                    #pragma unroll
                    for (int item = 0; item < bh.num_elements; ++item) {
                        const float value = bh.x[item];
                        const float high = wmma::__float_to_tf32(value);
                        const float middle =
                            wmma::__float_to_tf32(value - high);
                        bh.x[item] = high;
                        bm.x[item] = middle;
                        bl.x[item] =
                            wmma::__float_to_tf32(value - high - middle);
                    }
                    wmma::mma_sync(acc, ah, bh, acc);
                    wmma::mma_sync(acc, am, bh, acc);
                    wmma::mma_sync(acc, ah, bm, acc);
                    wmma::mma_sync(acc, am, bm, acc);
                    wmma::mma_sync(acc, al, bh, acc);
                    wmma::mma_sync(acc, ah, bl, acc);
                }
                wmma::store_matrix_sync(
                    temporary + tile_row * 16 * 32 + tile_column * 16,
                    acc, 32, wmma::mem_row_major);
                __syncthreads();

                const float* second_left = cross_product
                    ? &wmma_tb[subgroup][0][0]
                    : &wmma_ta[subgroup][0][0];
                const float* second_right = &wmma_h0[subgroup][0][0];
                float* result = cross_product
                    ? &wmma_b[subgroup][0][0]
                    : &wmma_a[subgroup][0][0];
                wmma::fill_fragment(acc, 0.0f);
                #pragma unroll
                for (int k = 0; k < 32; k += 8) {
                    wmma::fragment<wmma::matrix_a, 16, 16, 8,
                        wmma::precision::tf32, wmma::row_major> ah, am, al;
                    wmma::fragment<wmma::matrix_b, 16, 16, 8,
                        wmma::precision::tf32, wmma::row_major> bh, bm, bl;
                    wmma::load_matrix_sync(
                        ah, second_left + tile_row * 16 * 32 + k, 32);
                    wmma::load_matrix_sync(
                        bh, second_right + k * 32 + tile_column * 16, 32);
                    #pragma unroll
                    for (int item = 0; item < ah.num_elements; ++item) {
                        const float value = ah.x[item];
                        const float high = wmma::__float_to_tf32(value);
                        const float middle =
                            wmma::__float_to_tf32(value - high);
                        ah.x[item] = high;
                        am.x[item] = middle;
                        al.x[item] =
                            wmma::__float_to_tf32(value - high - middle);
                    }
                    #pragma unroll
                    for (int item = 0; item < bh.num_elements; ++item) {
                        const float value = bh.x[item];
                        const float high = wmma::__float_to_tf32(value);
                        const float middle =
                            wmma::__float_to_tf32(value - high);
                        bh.x[item] = high;
                        bm.x[item] = middle;
                        bl.x[item] =
                            wmma::__float_to_tf32(value - high - middle);
                    }
                    wmma::mma_sync(acc, ah, bh, acc);
                    wmma::mma_sync(acc, am, bh, acc);
                    wmma::mma_sync(acc, ah, bm, acc);
                    wmma::mma_sync(acc, am, bm, acc);
                    wmma::mma_sync(acc, al, bh, acc);
                    wmma::mma_sync(acc, ah, bl, acc);
                }
                wmma::store_matrix_sync(
                    result + tile_row * 16 * 32 + tile_column * 16,
                    acc, 32, wmma::mem_row_major);
                __syncthreads();

                for (int index = linear; index < 32 * 32; index += 8 * 32) {
                    const int row = index >> 5;
                    const int column = index & 31;
                    const float diagonal = 0.5f *
                        (wmma_a[subgroup][row][column]
                         + wmma_a[subgroup][column][row]);
                    matrices[matrix_base
                        + (long long)(support_start + row) * n
                        + support_start + column] = diagonal;
                    if (row < wmma_next_length)
                        matrices[matrix_base
                            + (long long)(support_start + bandwidth + row) * n
                            + support_start + column] =
                            wmma_b[subgroup][row][column];
                }
                if (diamond_first) {
                    __threadfence();
                    __syncthreads();
                    if (local_warp == 0 && lane == 0)
                        atomicExch((int*)&ready0[block], epoch + 1);
                }
                continue;
            }

            // Diagonal tile H_k A_kk H_k.'''
    if source.count(anchor) != 1:
        raise RuntimeError("E1681 update anchor changed")
    return source.replace(anchor, branch, 1)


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


def paired(production, candidate, pairs=24):
    production(); candidate(); torch.cuda.synchronize()
    samples = {"production": [], "candidate": []}
    savings = []
    for pair in range(pairs):
        order = (("production", production), ("candidate", candidate))
        if pair & 1:
            order = tuple(reversed(order))
        local = {}
        for label, function in order:
            local[label] = elapsed(function)
            samples[label].append(local[label])
        savings.append(local["production"] - local["candidate"])
    return {
        "production_median_ms": statistics.median(samples["production"]),
        "candidate_median_ms": statistics.median(samples["candidate"]),
        "paired_saving_median_ms": statistics.median(savings),
        "candidate_faster_pairs": sum(value > 0 for value in savings),
        "pairs": pairs,
        "samples_ms": samples,
        "paired_savings_ms": savings,
    }


@torch.no_grad()
def main():
    if digest() != EXPECTED:
        raise RuntimeError(f"source drift: {digest()}")
    band = base.assets.common_band()
    reference = chase(band.clone(), False)
    trial = chase(band.clone(), True)
    torch.cuda.synchronize()
    equality = difference(reference, trial)
    stage_ab = parent_checker = parent_ab = None
    finite = bool(torch.isfinite(trial[0]).all() and torch.isfinite(trial[1]).all())
    matrix_relative = float(
        (reference[0] - trial[0]).norm()
        / reference[0].norm().clamp_min(1.0e-30)
    )
    data = base.matrix_for()
    output = parent(data, True)
    parent_checker = list(check_implementation(data, output))
    if parent_checker[0]:
        stage_ab = paired(
            lambda: chase(band.clone(), False),
            lambda: chase(band.clone(), True),
        )
        parent_ab = paired(
            lambda: parent(data, False), lambda: parent(data, True)
        )
    result = {
        "experiment": "E1681 B32 WMMA quad update",
        "submission_sha256": digest(),
        "default_queue_only": True,
        "finite": finite,
        "difference": equality,
        "matrix_relative_l2": matrix_relative,
        "parent_checker": parent_checker,
        "stage_ab": stage_ab,
        "parent_ab": parent_ab,
        "decision": (
            "CONTINUE"
            if parent_ab is not None
            and parent_ab["paired_saving_median_ms"] >= 0.1
            else "NO_GO"
        ),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
