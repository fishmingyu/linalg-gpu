"""Research-only n=352 dense-path profiling and optimization on GPU3.

This file deliberately does not modify submission.py.  It is a convenient
place to compare the current split solver against algebraically equivalent
variants and to fuzz their invariant residuals.
"""

from __future__ import annotations

import argparse
import functools
import statistics
from collections.abc import Callable

import torch
import triton
import triton.language as tl

import submission as sub
from reference import check_implementation, generate_input


@functools.lru_cache(maxsize=None)
def block176_reduce_kernel(panel: int):
    if panel == 4:
        return sub._e185_reduce176_block4_kernel()
    name = f"tmp_gpu3_reduce176_block{panel}"
    source = (
        sub._E185_N176_BLOCK4_REDUCE_SOURCE
        .replace(sub._E185_N176_BLOCK4_REDUCE_NAME, name)
        .replace("constexpr int N=176,TRI=N*(N+1)/2,B=4;",
                 f"constexpr int N=176,TRI=N*(N+1)/2,B={panel};")
    )
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source, name), name)


@functools.lru_cache(maxsize=1)
def potrf176_wmma_kernel():
    """Research WMMA trailing-update variant of the owned CQR factor."""
    name = "tmp_gpu3_potrf176_wmma_tf32"
    source = sub._N176_CHOLESKYQR_SOURCE.replace(
        "#include <cuda_runtime.h>",
        "#include <cuda_runtime.h>\n#include <mma.h>\nnamespace wmma=nvcuda::wmma;",
        1,
    ).replace("potrf176_block16_ridge", name, 1)
    old = '''        for (int index = tid; index < NN; index += (int)blockDim.x) {
            const int row = index / N;
            const int column = index - row * N;
            if (row >= end && column >= end && row >= column) {
                float value = factor[index];
                #pragma unroll
                for (int k_offset = 0; k_offset < PANEL; ++k_offset) {
                    const int k = panel + k_offset;
                    if (k >= N) break;
                    value = fmaf(-factor[row * N + k],
                                 factor[column * N + k], value);
                }
                factor[index] = value;
            }
        }
        __syncthreads();'''
    new = '''        // Tensorize the rank-16 Schur update.  N and every panel edge
        // are multiples of 16, so every live tile is an exact WMMA tile.
        const int warp = tid >> 5;
        const int trailing_tiles = (N - end) / 16;
        for (int tile = warp; tile < trailing_tiles * trailing_tiles;
             tile += blockDim.x / 32) {
            const int tile_row = tile / trailing_tiles;
            const int tile_col = tile - tile_row * trailing_tiles;
            if (tile_row >= tile_col) {
                const int row = end + 16 * tile_row;
                const int col = end + 16 * tile_col;
                wmma::fragment<wmma::accumulator,16,16,8,float> acc;
                wmma::load_matrix_sync(acc, factor + row * N + col,
                                       N, wmma::mem_row_major);
                #pragma unroll
                for (int k0 = 0; k0 < 16; k0 += 8) {
                    wmma::fragment<wmma::matrix_a,16,16,8,
                                   wmma::precision::tf32,wmma::row_major> a;
                    wmma::fragment<wmma::matrix_a,16,16,8,
                                   wmma::precision::tf32,wmma::row_major> al;
                    wmma::fragment<wmma::matrix_b,16,16,8,
                                   wmma::precision::tf32,wmma::col_major> b;
                    wmma::fragment<wmma::matrix_b,16,16,8,
                                   wmma::precision::tf32,wmma::col_major> bl;
                    wmma::load_matrix_sync(a, factor + row * N + panel + k0, N);
                    wmma::load_matrix_sync(b, factor + col * N + panel + k0, N);
                    #pragma unroll
                    for (int item = 0; item < a.num_elements; ++item) {
                        const float value = a.x[item];
                        const float high = wmma::__float_to_tf32(value);
                        a.x[item] = -high;
                        al.x[item] = -wmma::__float_to_tf32(value - high);
                    }
                    #pragma unroll
                    for (int item = 0; item < b.num_elements; ++item) {
                        const float value = b.x[item];
                        const float high = wmma::__float_to_tf32(value);
                        b.x[item] = high;
                        bl.x[item] = wmma::__float_to_tf32(value - high);
                    }
                    wmma::mma_sync(acc, a, b, acc);
                    wmma::mma_sync(acc, al, b, acc);
                    wmma::mma_sync(acc, a, bl, acc);
                }
                wmma::store_matrix_sync(factor + row * N + col, acc,
                                        N, wmma::mem_row_major);
            }
        }
        __syncthreads();'''
    if source.count(old) != 1:
        raise RuntimeError("potrf trailing template changed")
    source = source.replace(old, new, 1)
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source, name), name)


@triton.jit
def _gram352_tf32x3_kernel(q, gram, n: tl.constexpr, block: tl.constexpr):
    batch = tl.program_id(0)
    tile_m = tl.program_id(1)
    tile_n = tl.program_id(2)
    rows = tile_m * block + tl.arange(0, block)
    cols = tile_n * block + tl.arange(0, block)
    acc = tl.zeros((block, block), tl.float32)
    for start in tl.range(0, n, block, num_stages=3):
        inner = start + tl.arange(0, block)
        # q.T tile, followed by q tile.
        a = tl.load(
            q + batch * n * n + inner[:, None] * n + rows[None, :],
            mask=(inner[:, None] < n) & (rows[None, :] < n),
            other=0.0,
        )
        b = tl.load(
            q + batch * n * n + inner[:, None] * n + cols[None, :],
            mask=(inner[:, None] < n) & (cols[None, :] < n),
            other=0.0,
        )
        acc += tl.dot(tl.trans(a), b, input_precision="tf32x3")
    tl.store(
        gram + batch * n * n + rows[:, None] * n + cols[None, :],
        acc,
        mask=(rows[:, None] < n) & (cols[None, :] < n),
    )


@triton.jit
def _newton352_tf32x3_kernel(q, gram, output, n: tl.constexpr, block: tl.constexpr):
    batch = tl.program_id(0)
    tile_m = tl.program_id(1)
    tile_n = tl.program_id(2)
    rows = tile_m * block + tl.arange(0, block)
    cols = tile_n * block + tl.arange(0, block)
    acc = tl.zeros((block, block), tl.float32)
    for start in tl.range(0, n, block, num_stages=3):
        inner = start + tl.arange(0, block)
        a = tl.load(
            q + batch * n * n + rows[:, None] * n + inner[None, :],
            mask=(rows[:, None] < n) & (inner[None, :] < n),
            other=0.0,
        )
        b = tl.load(
            gram + batch * n * n + inner[:, None] * n + cols[None, :],
            mask=(inner[:, None] < n) & (cols[None, :] < n),
            other=0.0,
        )
        acc += tl.dot(a, b, input_precision="tf32x3")
    old = tl.load(
        q + batch * n * n + rows[:, None] * n + cols[None, :],
        mask=(rows[:, None] < n) & (cols[None, :] < n),
        other=0.0,
    )
    tl.store(
        output + batch * n * n + rows[:, None] * n + cols[None, :],
        1.5 * old - 0.5 * acc,
        mask=(rows[:, None] < n) & (cols[None, :] < n),
    )


@triton.jit
def _symmetric_square352_kernel(
    matrix, output, n: tl.constexpr, block: tl.constexpr,
    compressed: tl.constexpr = False,
):
    batch = tl.program_id(0)
    tile_m = tl.program_id(1)
    tile_n = tl.program_id(2)
    if compressed:
        tile = tile_m
        tile_m = tl.where(
            tile < 6, 0,
            tl.where(tile < 11, 1,
            tl.where(tile < 15, 2,
            tl.where(tile < 18, 3, tl.where(tile < 20, 4, 5)))),
        )
        base = tl.where(
            tile_m == 0, 0,
            tl.where(tile_m == 1, 6,
            tl.where(tile_m == 2, 11,
            tl.where(tile_m == 3, 15, tl.where(tile_m == 4, 18, 20)))),
        )
        tile_n = tile_m + tile - base
    # The matrix is symmetric and this is a polynomial square.  Lower-tile
    # programs are empty; upper tiles publish both themselves and a transpose.
    if tile_n >= tile_m:
        rows = tile_m * block + tl.arange(0, block)
        cols = tile_n * block + tl.arange(0, block)
        acc = tl.zeros((block, block), tl.float32)
        for start in tl.range(0, n, block, num_stages=3):
            inner = start + tl.arange(0, block)
            a = tl.load(
                matrix + batch * n * n + rows[:, None] * n + inner[None, :],
                mask=(rows[:, None] < n) & (inner[None, :] < n),
                other=0.0,
            )
            b = tl.load(
                matrix + batch * n * n + inner[:, None] * n + cols[None, :],
                mask=(inner[:, None] < n) & (cols[None, :] < n),
                other=0.0,
            )
            acc += tl.dot(a, b)
        if tile_n == tile_m:
            acc = 0.5 * (acc + tl.trans(acc))
        mask = (rows[:, None] < n) & (cols[None, :] < n)
        tl.store(
            output + batch * n * n + rows[:, None] * n + cols[None, :],
            acc, mask=mask,
        )
        tl.store(
            output + batch * n * n + cols[:, None] * n + rows[None, :],
            tl.trans(acc), mask=tl.trans(mask),
        )


@triton.jit
def _symmetric_sign_update352_kernel(
    matrix, square, output, n: tl.constexpr, block: tl.constexpr,
    compressed: tl.constexpr = False,
):
    batch = tl.program_id(0)
    tile_m = tl.program_id(1)
    tile_n = tl.program_id(2)
    if compressed:
        tile = tile_m
        tile_m = tl.where(
            tile < 6, 0,
            tl.where(tile < 11, 1,
            tl.where(tile < 15, 2,
            tl.where(tile < 18, 3, tl.where(tile < 20, 4, 5)))),
        )
        base = tl.where(
            tile_m == 0, 0,
            tl.where(tile_m == 1, 6,
            tl.where(tile_m == 2, 11,
            tl.where(tile_m == 3, 15, tl.where(tile_m == 4, 18, 20)))),
        )
        tile_n = tile_m + tile - base
    if tile_n >= tile_m:
        rows = tile_m * block + tl.arange(0, block)
        cols = tile_n * block + tl.arange(0, block)
        acc = tl.zeros((block, block), tl.float32)
        for start in tl.range(0, n, block, num_stages=3):
            inner = start + tl.arange(0, block)
            a = tl.load(
                matrix + batch * n * n + rows[:, None] * n + inner[None, :],
                mask=(rows[:, None] < n) & (inner[None, :] < n),
                other=0.0,
            )
            b = tl.load(
                square + batch * n * n + inner[:, None] * n + cols[None, :],
                mask=(inner[:, None] < n) & (cols[None, :] < n),
                other=0.0,
            )
            acc += tl.dot(a, b)
        old = tl.load(
            matrix + batch * n * n + rows[:, None] * n + cols[None, :],
            mask=(rows[:, None] < n) & (cols[None, :] < n),
            other=0.0,
        ).to(tl.float32)
        result = 1.5 * old - 0.5 * acc
        if tile_n == tile_m:
            result = 0.5 * (result + tl.trans(result))
        mask = (rows[:, None] < n) & (cols[None, :] < n)
        tl.store(
            output + batch * n * n + rows[:, None] * n + cols[None, :],
            result, mask=mask,
        )
        tl.store(
            output + batch * n * n + cols[:, None] * n + rows[None, :],
            tl.trans(result), mask=tl.trans(mask),
        )


@triton.jit
def _symmetric_quintic_update352_kernel(
    matrix, square, fourth, output, n: tl.constexpr, block: tl.constexpr
):
    batch = tl.program_id(0)
    tile_m = tl.program_id(1)
    tile_n = tl.program_id(2)
    if tile_n >= tile_m:
        rows = tile_m * block + tl.arange(0, block)
        cols = tile_n * block + tl.arange(0, block)
        acc = tl.zeros((block, block), tl.float32)
        for start in tl.range(0, n, block, num_stages=1):
            inner = start + tl.arange(0, block)
            a = tl.load(
                matrix + batch * n * n + rows[:, None] * n + inner[None, :],
                mask=(rows[:, None] < n) & (inner[None, :] < n),
                other=0.0,
            )
            s2 = tl.load(
                square + batch * n * n + inner[:, None] * n + cols[None, :],
                mask=(inner[:, None] < n) & (cols[None, :] < n),
                other=0.0,
            ).to(tl.float32)
            s4 = tl.load(
                fourth + batch * n * n + inner[:, None] * n + cols[None, :],
                mask=(inner[:, None] < n) & (cols[None, :] < n),
                other=0.0,
            ).to(tl.float32)
            identity = (inner[:, None] == cols[None, :]).to(tl.float32)
            control = 1.875 * identity - 1.25 * s2 + 0.375 * s4
            acc += tl.dot(a, control.to(tl.float16))
        if tile_n == tile_m:
            acc = 0.5 * (acc + tl.trans(acc))
        mask = (rows[:, None] < n) & (cols[None, :] < n)
        tl.store(
            output + batch * n * n + rows[:, None] * n + cols[None, :],
            acc, mask=mask,
        )
        tl.store(
            output + batch * n * n + cols[:, None] * n + rows[None, :],
            tl.trans(acc), mask=tl.trans(mask),
        )


@torch.no_grad()
def symmetric_sign_iterations(sign: torch.Tensor, steps: int, *, block: int = 64):
    batch, n, _ = sign.shape
    if n != 352 or block != 64:
        raise ValueError("compressed triangular mapping is specialized for n352/b64")
    grid = (batch, 21, 1)
    square = torch.empty_like(sign)
    buffer = torch.empty_like(sign)
    for _ in range(steps):
        _symmetric_square352_kernel[grid](
            sign, square, n=n, block=block, compressed=True,
            num_warps=4, num_stages=1
        )
        _symmetric_sign_update352_kernel[grid](
            sign, square, buffer,
            n=n, block=block, compressed=True, num_warps=4, num_stages=1,
        )
        sign, buffer = buffer, sign
    return sign


@torch.no_grad()
def symmetric_quintic_sign_iterations(
    sign: torch.Tensor, steps: int, *, block: int = 64
):
    batch, n, _ = sign.shape
    grid = (batch, triton.cdiv(n, block), triton.cdiv(n, block))
    for _ in range(steps):
        square = torch.empty_like(sign)
        _symmetric_square352_kernel[grid](
            sign, square, n=n, block=block, num_warps=4, num_stages=1
        )
        fourth = torch.empty_like(sign)
        _symmetric_square352_kernel[grid](
            square, fourth, n=n, block=block, num_warps=4, num_stages=1
        )
        output = torch.empty_like(sign)
        _symmetric_quintic_update352_kernel[grid](
            sign, square, fourth, output,
            n=n, block=block, num_warps=4, num_stages=1,
        )
        sign = output
    return sign


@torch.no_grad()
def symmetric_square(matrix: torch.Tensor, *, block: int = 64):
    batch, n, _ = matrix.shape
    output = torch.empty_like(matrix)
    _symmetric_square352_kernel[(batch, 21, 1)](
        matrix, output, n=n, block=block, compressed=True,
        num_warps=4, num_stages=1
    )
    return output


@torch.no_grad()
def newton352_tf32x3(q: torch.Tensor, *, block: int = 64):
    batch, n, _ = q.shape
    gram = torch.empty_like(q)
    grid = (batch, triton.cdiv(n, block), triton.cdiv(n, block))
    _gram352_tf32x3_kernel[grid](
        q, gram, n=n, block=block, num_warps=8, num_stages=3
    )
    output = torch.empty_like(q)
    _newton352_tf32x3_kernel[grid](
        q, gram, output, n=n, block=block, num_warps=8, num_stages=3
    )
    return output


def timed(fn: Callable[[], object], *, warmup: int = 4, repeats: int = 21):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    samples = []
    result = None
    for _ in range(repeats):
        begin = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        begin.record()
        result = fn()
        end.record()
        torch.cuda.synchronize()
        samples.append(begin.elapsed_time(end))
    return result, samples


@torch.no_grad()
def cqr176_variant(
    matrix: torch.Tensor, *, gram_precision: str = "highest",
    wmma_potrf: bool = False,
):
    """One-pass owned CQR176 with a selectable Gram tensor precision."""
    batch, rows, _ = matrix.shape
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision(gram_precision)
    gram = matrix.mT @ matrix
    torch.set_float32_matmul_precision(previous)
    lower = torch.empty_like(gram)
    (potrf176_wmma_kernel() if wmma_potrf else
     sub._n176_choleskyqr_kernel("potrf176_block16_ridge")).launch(
        (batch, 1, 1), ((640 if wmma_potrf else 768), 1, 1),
        (gram, lower, batch, 1.0e-6),
        shared_mem=(176 * 176 + 1) * 4,
    )
    output = torch.empty_like(matrix)
    sub._n176_choleskyqr_kernel("right_trsm176_block16_rows16").launch(
        (batch, (rows + 15) // 16, 1), (256, 1, 1),
        (matrix, lower, output, batch, rows),
        shared_mem=176 * 16 * 4,
    )
    return output


@torch.no_grad()
def child176_variant(
    data: torch.Tensor, *, sturm_steps: int = 20, parallel_mgs: bool = False,
    block4_reduce: bool = False, reduction_panel: int = 1,
):
    batch = data.shape[0]
    vectors = torch.empty_like(data)
    values = torch.empty(data.shape[:-1], device=data.device)
    saved = torch.empty_like(data)
    diagonal = torch.empty_like(values)
    off_diagonal = torch.empty_like(values)
    timers = torch.empty((batch, 5), device=data.device, dtype=torch.int64)
    if block4_reduce or reduction_panel != 1:
        panel = 4 if block4_reduce else reduction_panel
        block176_reduce_kernel(panel).launch(
            (batch, 1, 1), (768, 1, 1),
            (data, saved, diagonal, off_diagonal, timers),
            shared_mem=(
                sub._E148_N176_TRI + 2 * panel * 176 + 176 + 32 + 2 * panel
            ) * 4,
        )
    else:
        sub._e148_reduce176_kernel().launch(
            (batch, 1, 1), (768, 1, 1),
            (data, saved, diagonal, off_diagonal, timers),
            shared_mem=sub._E148_REDUCE176_SHARED_BYTES,
        )
    sub._e148_solve176_kernel(sturm_steps, parallel_mgs=parallel_mgs).launch(
        (batch * 2, 1, 1), (256, 1, 1),
        (saved, diagonal, off_diagonal, vectors, values, timers),
        shared_mem=sub._E148_SOLVE176_SHARED_BYTES,
    )
    return sub._tensor_wy_backtransform_saved_(vectors, saved), values


def profile_once(data: torch.Tensor):
    batch, n, _ = data.shape
    rank = n // 2
    events = [torch.cuda.Event(enable_timing=True) for _ in range(12)]
    labels = [
        "probe",
        "sign+P4",
        "low CQR1",
        "low apply+CQR2",
        "high completion",
        "transform+pack",
        "children 176 EVD",
        "child replay",
        "boundary24",
        "sort+gather",
        "final Newton",
    ]
    previous_precision = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("high")
    try:
        events[0].record()
        stats = sub._e096_fused_lanczos3(data, steps=3, probes=1)
        events[1].record()
        eye = torch.eye(n, device=data.device).expand(batch, -1, -1)
        center = data.diagonal(dim1=-2, dim2=-1).mean(dim=-1)
        _, lower, upper = stats
        radius = torch.maximum(
            (lower - center).abs(), (upper - center).abs()
        ).clamp_min(1.0e-20) * 1.2
        sign = (
            (data - center[:, None, None] * eye) / radius[:, None, None]
        ).to(torch.float16)
        for _ in range(7):
            square = torch.bmm(sign, sign)
            sign = torch.baddbmm(sign, sign, square, beta=1.5, alpha=-0.5)
        low_projector = 0.5 * (eye - sign.float())
        operator = low_projector @ low_projector
        operator = operator @ operator
        low = operator[:, :, :rank].contiguous()
        events[2].record()
        low = sub._cholesky_orthonormalize_cuda176(
            low,
            passes=1,
            ridge=1.0e-6,
            final_ridge=1.0e-8,
            inverse_precision="highest",
        )
        events[3].record()
        low = operator @ low
        low = sub._cholesky_orthonormalize_cuda176(
            low,
            passes=1,
            ridge=1.0e-6,
            final_ridge=1.0e-8,
            inverse_precision="highest",
        )
        events[4].record()
        torch.set_float32_matmul_precision("highest")
        high = eye[:, :, rank:] - low @ low[:, rank:, :].mT
        high = torch.baddbmm(high, low, low.mT @ high, beta=1.0, alpha=-1.0)
        torch.set_float32_matmul_precision("high")
        high = sub._cholesky_orthonormalize_cuda176(
            high,
            passes=1,
            ridge=1.0e-6,
            final_ridge=1.0e-8,
            inverse_precision="highest",
        )
        basis = torch.cat((low, high), dim=-1)
        events[5].record()
        transformed = basis.mT @ data @ basis
        children = torch.cat(
            (transformed[:, :rank, :rank], transformed[:, rank:, rank:]), dim=0
        ).contiguous()
        events[6].record()
        child_vectors, child_values = sub._small_n176_eigh(children)
        events[7].record()
        vectors = torch.empty_like(data)
        torch.bmm(
            basis[:, :, :rank], child_vectors[:batch], out=vectors[:, :, :rank]
        )
        torch.bmm(
            basis[:, :, rank:], child_vectors[batch:], out=vectors[:, :, rank:]
        )
        values = torch.cat((child_values[:batch], child_values[batch:]), dim=-1)
        events[8].record()
        begin, end = rank - 12, rank + 12
        window = vectors[:, :, begin:end]
        rotation, local_values = sub._small_n24_eigh(window.mT @ data @ window)
        vectors[:, :, begin:end] = window @ rotation
        values[:, begin:end] = local_values
        events[9].record()
        values, order = values.sort(dim=-1)
        vectors = vectors.gather(2, order[:, None, :].expand(-1, n, -1))
        events[10].record()
        torch.set_float32_matmul_precision("highest")
        gram = vectors.mT @ vectors
        vectors = torch.baddbmm(vectors, vectors, gram, beta=1.5, alpha=-0.5)
        events[11].record()
        torch.cuda.synchronize()
        pieces = [events[i].elapsed_time(events[i + 1]) for i in range(11)]
        return (vectors, values), list(zip(labels, pieces)), sum(pieces)
    finally:
        torch.set_float32_matmul_precision(previous_precision)


@torch.no_grad()
def solve_variant(
    data: torch.Tensor,
    *,
    lanczos_stats: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    fast176: bool = False,
    sign_steps: int = 7,
    symmetric_sign: bool = False,
    quintic_sign_steps: int = 0,
    fp32_sign_steps: int = 0,
    operator_power: int = 4,
    symmetric_operator: bool = False,
    low_second_apply: bool = True,
    low_second_newton: int = 0,
    high_second_projection: bool = True,
    high_mode: str = "project_low",
    high_post_projection: bool = False,
    high_post_newton: bool = False,
    cqr_gram_precision: str = "highest",
    cqr_wmma_potrf: bool = False,
    low_post_newton: bool = False,
    child_sturm_steps: int = 20,
    child_parallel_mgs: bool = False,
    child_block4_reduce: bool = False,
    child_reduction_panel: int = 1,
    child_newton: bool = False,
    boundary_rotation_newton: int = 0,
    boundary: bool = True,
    final_newton: bool = True,
    final_newton_precision: str = "highest",
    final_newton_impl: str = "torch",
):
    """Small controlled variants of the current n352 mathematical path."""
    batch, n, _ = data.shape
    rank = n // 2
    previous_precision = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("high")
    try:
        stats = (
            lanczos_stats if lanczos_stats is not None else
            sub._e096_fused_lanczos3(data, steps=3, probes=1)
        )
        eye = torch.eye(n, device=data.device).expand(batch, -1, -1)
        center = data.diagonal(dim1=-2, dim2=-1).mean(dim=-1)
        _, lower, upper = stats
        radius = torch.maximum(
            (lower - center).abs(), (upper - center).abs()
        ).clamp_min(1.0e-20) * 1.2
        sign = (
            (data - center[:, None, None] * eye) / radius[:, None, None]
        ).half()
        if quintic_sign_steps:
            sign = symmetric_quintic_sign_iterations(sign, quintic_sign_steps)
        elif symmetric_sign:
            sign = symmetric_sign_iterations(sign, sign_steps)
        else:
            for _ in range(sign_steps):
                square = torch.bmm(sign, sign)
                sign = torch.baddbmm(sign, sign, square, beta=1.5, alpha=-0.5)
        sign32 = sign.float()
        for _ in range(fp32_sign_steps):
            sign_square32 = sign32 @ sign32
            sign32 = torch.baddbmm(
                sign32, sign32, sign_square32, beta=1.5, alpha=-0.5
            )
        projector = 0.5 * (eye - sign32)
        operator = projector
        if operator_power >= 2:
            operator = (
                symmetric_square(operator) if symmetric_operator
                else operator @ operator
            )
        if operator_power >= 4:
            operator = (
                symmetric_square(operator) if symmetric_operator
                else operator @ operator
            )
        if operator_power >= 8:
            operator = (
                symmetric_square(operator) if symmetric_operator
                else operator @ operator
            )
        low = operator[:, :, :rank].contiguous()
        low = (
            sub._cholesky_orthonormalize_cuda176(
                low, passes=1, ridge=1.0e-6, final_ridge=1.0e-8,
                inverse_precision="highest"
            ) if cqr_gram_precision == "highest" and not cqr_wmma_potrf else
            cqr176_variant(
                low, gram_precision=cqr_gram_precision,
                wmma_potrf=cqr_wmma_potrf,
            )
        )
        if low_second_apply:
            low = operator @ low
            if low_second_newton:
                torch.set_float32_matmul_precision("highest")
                for _ in range(low_second_newton):
                    low_gram = low.mT @ low
                    low = torch.baddbmm(
                        low, low, low_gram, beta=1.5, alpha=-0.5
                    )
                torch.set_float32_matmul_precision("high")
            else:
                low = (
                    sub._cholesky_orthonormalize_cuda176(
                        low, passes=1, ridge=1.0e-6, final_ridge=1.0e-8,
                        inverse_precision="highest"
                    ) if cqr_gram_precision == "highest" and not cqr_wmma_potrf else
                    cqr176_variant(
                        low, gram_precision=cqr_gram_precision,
                        wmma_potrf=cqr_wmma_potrf,
                    )
                )
        if low_post_newton:
            torch.set_float32_matmul_precision("highest")
            low_gram = low.mT @ low
            low = torch.baddbmm(
                low, low, low_gram, beta=1.5, alpha=-0.5
            )
        torch.set_float32_matmul_precision("highest")
        if high_mode == "project_low":
            high = eye[:, :, rank:] - low @ low[:, rank:, :].mT
            if high_second_projection:
                high = torch.baddbmm(
                    high, low, low.mT @ high, beta=1.0, alpha=-1.0
                )
        elif high_mode == "operator_complement":
            high = (eye - operator)[:, :, rank:].contiguous()
        elif high_mode == "sign_complement":
            high = (0.5 * (eye + sign.float()))[:, :, rank:].contiguous()
        else:
            raise ValueError(high_mode)
        torch.set_float32_matmul_precision("high")
        high = (
            sub._cholesky_orthonormalize_cuda176(
                high, passes=1, ridge=1.0e-6, final_ridge=1.0e-8,
                inverse_precision="highest"
            ) if cqr_gram_precision == "highest" and not cqr_wmma_potrf else
            cqr176_variant(
                high, gram_precision=cqr_gram_precision,
                wmma_potrf=cqr_wmma_potrf,
            )
        )
        if high_post_newton:
            torch.set_float32_matmul_precision("highest")
            high_gram = high.mT @ high
            high = torch.baddbmm(
                high, high, high_gram, beta=1.5, alpha=-0.5
            )
        if high_post_projection:
            torch.set_float32_matmul_precision("highest")
            high = torch.baddbmm(
                high, low, low.mT @ high, beta=1.0, alpha=-1.0
            )
        torch.set_float32_matmul_precision("high")
        basis = torch.cat((low, high), dim=-1)
        transformed = basis.mT @ data @ basis
        children = torch.cat(
            (transformed[:, :rank, :rank], transformed[:, rank:, rank:]), dim=0
        ).contiguous()
        if fast176:
            child_vectors, child_values = sub._e185_fast_n176_eigh(children)
        elif (child_sturm_steps != 20 or child_parallel_mgs
              or child_block4_reduce or child_reduction_panel != 1):
            child_vectors, child_values = child176_variant(
                children,
                sturm_steps=child_sturm_steps,
                parallel_mgs=child_parallel_mgs,
                block4_reduce=child_block4_reduce,
                reduction_panel=child_reduction_panel,
            )
        else:
            child_vectors, child_values = sub._small_n176_eigh(children)
        if child_newton:
            torch.set_float32_matmul_precision("highest")
            child_gram = child_vectors.mT @ child_vectors
            child_vectors = torch.baddbmm(
                child_vectors,
                child_vectors,
                child_gram,
                beta=1.5,
                alpha=-0.5,
            )
            torch.set_float32_matmul_precision("high")
        vectors = torch.empty_like(data)
        torch.bmm(
            basis[:, :, :rank], child_vectors[:batch], out=vectors[:, :, :rank]
        )
        torch.bmm(
            basis[:, :, rank:], child_vectors[batch:], out=vectors[:, :, rank:]
        )
        values = torch.cat((child_values[:batch], child_values[batch:]), dim=-1)
        if boundary:
            begin, end = rank - 12, rank + 12
            window = vectors[:, :, begin:end]
            rotation, local_values = sub._small_n24_eigh(window.mT @ data @ window)
            if boundary_rotation_newton:
                torch.set_float32_matmul_precision("highest")
                for _ in range(boundary_rotation_newton):
                    rotation_gram = rotation.mT @ rotation
                    rotation = torch.baddbmm(
                        rotation,
                        rotation,
                        rotation_gram,
                        beta=1.5,
                        alpha=-0.5,
                    )
                torch.set_float32_matmul_precision("high")
            vectors[:, :, begin:end] = window @ rotation
            values[:, begin:end] = local_values
        values, order = values.sort(dim=-1)
        vectors = vectors.gather(2, order[:, None, :].expand(-1, n, -1))
        if final_newton:
            if final_newton_impl == "tf32x3":
                vectors = newton352_tf32x3(vectors)
            else:
                torch.set_float32_matmul_precision(final_newton_precision)
                gram = vectors.mT @ vectors
                vectors = torch.baddbmm(
                    vectors, vectors, gram, beta=1.5, alpha=-0.5
                )
        return vectors, values
    finally:
        torch.set_float32_matmul_precision(previous_precision)


@torch.no_grad()
def solve_deferred_guard(data: torch.Tensor):
    """Preserve the existing input guard but consume it after useful work.

    The current dispatch synchronizes the host immediately after the probe.
    On accepted dense inputs that leaves the GPU idle before the split solver
    is even launched.  The probe result is independent of the solve, so queue
    the ordinary candidate first and only read the already-computed flag at
    the end.  Rejected matrices retain the exact same torch.linalg fallback.
    """
    stats, dense_flags = sub._e133_n352_probe(data)
    try:
        candidate = sub._small_n352_eigh(data, lanczos_stats=stats)
    except torch.linalg.LinAlgError:
        candidate = None
    if candidate is not None and bool(dense_flags.all().item()):
        return candidate
    values, vectors = torch.linalg.eigh(data)
    return vectors, values


@torch.no_grad()
def solve_current_dispatch(data: torch.Tensor):
    """The current submission n352 branch, isolated for paired timing."""
    stats, dense_flags = sub._e133_n352_probe(data)
    if bool(dense_flags.all().item()):
        try:
            return sub._small_n352_eigh(data, lanczos_stats=stats)
        except torch.linalg.LinAlgError:
            pass
    values, vectors = torch.linalg.eigh(data)
    return vectors, values


BEST_KWARGS = dict(
    symmetric_sign=True,
    symmetric_operator=True,
    high_second_projection=False,
    child_block4_reduce=True,
    child_parallel_mgs=True,
    cqr_wmma_potrf=True,
    child_sturm_steps=19,
)


@torch.no_grad()
def solve_candidate_dispatch(data: torch.Tensor):
    """Drop-in research equivalent of the current guarded n352 branch."""
    stats, dense_flags = sub._e133_n352_probe(data)
    if bool(dense_flags.all().item()):
        try:
            return solve_variant(data, lanczos_stats=stats, **BEST_KWARGS)
        except torch.linalg.LinAlgError:
            pass
    values, vectors = torch.linalg.eigh(data)
    return vectors, values


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "mode", choices=("profile", "scan", "deferred"),
        default="profile", nargs="?"
    )
    args = parser.parse_args()
    data = generate_input(40, 352, 1, 123498, "dense")
    if args.mode == "profile":
        # Warm compilation / allocator state first.
        sub.custom_kernel(data)
        for iteration in range(5):
            output, pieces, total = profile_once(data)
            print(iteration, f"total={total:.4f}", " ".join(
                f"{label}={value:.4f}" for label, value in pieces
            ))
        print("check", check_implementation(data, output))
        return

    if args.mode == "deferred":
        # Alternate order in each pair to reduce thermal / clock bias.
        solve_current_dispatch(data)
        solve_deferred_guard(data)
        torch.cuda.synchronize()
        current_samples, deferred_samples = [], []
        for iteration in range(30):
            order = (
                (("current", solve_current_dispatch), ("deferred", solve_deferred_guard))
                if iteration % 2 == 0 else
                (("deferred", solve_deferred_guard), ("current", solve_current_dispatch))
            )
            for name, fn in order:
                begin = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                begin.record(); output = fn(data); end.record()
                torch.cuda.synchronize()
                (current_samples if name == "current" else deferred_samples).append(
                    begin.elapsed_time(end)
                )
        cm = statistics.median(current_samples)
        dm = statistics.median(deferred_samples)
        print("current", current_samples, cm)
        print("deferred", deferred_samples, dm)
        print("speedup", cm / dm, "reduction", 1.0 - dm / cm)
        print("check", check_implementation(data, output))
        return

    variants = {
        "base": {},
        "fast176": {"fast176": True},
        "sign6": {"sign_steps": 6},
        "cqr_high": {"cqr_gram_precision": "high"},
        "cqr_high_nohp2": {
            "cqr_gram_precision": "high", "high_second_projection": False
        },
        "sign8": {"sign_steps": 8},
        "sign8_no_low_apply": {"sign_steps": 8, "low_second_apply": False},
        "sign9_no_low_apply": {"sign_steps": 9, "low_second_apply": False},
        "power2": {"operator_power": 2},
        "power8_one_cqr": {"operator_power": 8, "low_second_apply": False},
        "no_low_apply": {"low_second_apply": False},
        "no_high_project2": {"high_second_projection": False},
        "operator_complement": {"high_mode": "operator_complement"},
        "sign_complement": {"high_mode": "sign_complement"},
        "s8_nolow_opcomp": {
            "sign_steps": 8,
            "low_second_apply": False,
            "high_mode": "operator_complement",
        },
        "s9_nolow_opcomp": {
            "sign_steps": 9,
            "low_second_apply": False,
            "high_mode": "operator_complement",
        },
        "no_boundary": {"boundary": False},
        "no_newton": {"final_newton": False},
        "postproj_no_newton": {
            "high_post_projection": True, "final_newton": False
        },
        "postproj_hnewton_no_final": {
            "high_post_projection": True,
            "high_post_newton": True,
            "final_newton": False,
        },
        "childnewton_postproj_no_final": {
            "child_newton": True,
            "high_post_projection": True,
            "final_newton": False,
        },
        "all_block_newton_no_final": {
            "low_post_newton": True,
            "high_post_projection": True,
            "high_post_newton": True,
            "child_newton": True,
            "boundary_rotation_newton": 1,
            "final_newton": False,
        },
        "fast176_no_newton": {"fast176": True, "final_newton": False},
    }
    for name, kwargs in variants.items():
        fn = lambda kwargs=kwargs: solve_variant(data, **kwargs)
        output, samples = timed(fn)
        print(name, f"median={statistics.median(samples):.4f}",
              f"min={min(samples):.4f}", check_implementation(data, output))


if __name__ == "__main__":
    main()
