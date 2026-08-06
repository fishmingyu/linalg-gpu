"""Research-only one-stage n256 leaf for the dense1024 recursion."""

from __future__ import annotations

from functools import lru_cache

import torch

import submission as sub


N = 256
_REDUCE_NAME = "research_reduce256_block4"
_SOLVE_NAME = "research_twisted256_from_diagonals_s26"
_REDUCE_SHARED_BYTES = (
    N * (N + 1) // 2 + 2 * 4 * N + N + 32 + 2 * 4
) * 4


@lru_cache(maxsize=1)
def _reduce_kernel():
    source = (
        sub._E185_N176_BLOCK4_REDUCE_SOURCE
        .replace("constexpr int N=176,TRI=N*(N+1)/2,B=4;",
                 "constexpr int N=256,TRI=N*(N+1)/2,B=4;")
        .replace("__launch_bounds__(768,1)", "__launch_bounds__(1024,1)")
        .replace(sub._E185_N176_BLOCK4_REDUCE_NAME, _REDUCE_NAME)
        .replace("float total=tid<24?scratch[tid]:0.f;",
                 "float total=tid<32?scratch[tid]:0.f;")
        .replace("total=tid<24?scratch[tid]:0.f;",
                 "total=tid<32?scratch[tid]:0.f;")
        .replace("constexpr int PAIRS=16,ROWS=48;",
                 "constexpr int PAIRS=16,ROWS=64;")
    )
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source, _REDUCE_NAME), _REDUCE_NAME)


def _solve_source() -> str:
    source = (
        sub.TRIDIAG_SOURCE
        .replace(sub.TRIDIAG_NAME, _SOLVE_NAME)
        .replace("step < 30", "step < 26")
    )
    old_signature = '''    const float* __restrict__ matrix,
    float* __restrict__ vectors,
    float* __restrict__ values,
    float* __restrict__ left_workspace) {'''
    new_signature = '''    const float* __restrict__ diagonal_input,
    const float* __restrict__ off_input,
    float* __restrict__ vectors,
    float* __restrict__ values,
    float* __restrict__ left_workspace) {'''
    if old_signature not in source:
        raise RuntimeError("twisted256 signature template changed")
    source = source.replace(old_signature, new_signature, 1)
    old_load = '''    diagonal[eigen] = matrix[mb + (long long)eigen * N + eigen];
    off[eigen] = eigen + 1 < N
        ? matrix[mb + (long long)(eigen + 1) * N + eigen] : 0.0f;'''
    new_load = '''    diagonal[eigen] = diagonal_input[(long long)batch * N + eigen];
    off[eigen] = off_input[(long long)batch * N + eigen];'''
    if old_load not in source:
        raise RuntimeError("twisted256 matrix-load template changed")
    return source.replace(old_load, new_load, 1)


@lru_cache(maxsize=1)
def _solve_kernel():
    return sub.CUDAKernel(
        sub._fast_nvrtc_compile(_solve_source(), _SOLVE_NAME), _SOLVE_NAME
    )


@torch.no_grad()
def reduce256(data: torch.Tensor):
    batch = data.shape[0]
    saved = torch.empty_like(data)
    diagonal = torch.empty((batch, N), device=data.device)
    off = torch.empty_like(diagonal)
    timers = torch.empty((batch, 5), device=data.device, dtype=torch.int64)
    _reduce_kernel().launch(
        (batch, 1, 1),
        (1024, 1, 1),
        (data, saved, diagonal, off, timers),
        shared_mem=_REDUCE_SHARED_BYTES,
    )
    return saved, diagonal, off


@torch.no_grad()
def solve256(diagonal: torch.Tensor, off: torch.Tensor):
    batch = diagonal.shape[0]
    vectors = torch.empty((batch, N, N), device=diagonal.device)
    values = torch.empty_like(diagonal)
    workspace = torch.empty_like(vectors)
    _solve_kernel().launch(
        (batch, 1, 1),
        (N, 1, 1),
        (diagonal, off, vectors, values, workspace),
    )
    return vectors, values


@torch.no_grad()
def direct_leaf(
    data: torch.Tensor,
    *,
    repair: bool = True,
    newton: bool = True,
):
    saved, diagonal, off = reduce256(data)
    vectors, values = solve256(diagonal, off)
    if repair:
        vectors = sub.repair_twisted256_adjacent(
            vectors, values, gap_threshold=1.0e-4
        )
    vectors = sub._tensor_wy_backtransform_saved_(vectors, saved)
    if newton:
        previous = torch.get_float32_matmul_precision()
        torch.set_float32_matmul_precision("highest")
        eye = torch.eye(N, device=data.device).expand(data.shape[0], -1, -1)
        vectors = 0.5 * vectors @ (3.0 * eye - vectors.mT @ vectors)
        torch.set_float32_matmul_precision(previous)
    return values, vectors
