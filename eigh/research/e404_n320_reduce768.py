"""Correct 768-thread tiling for the E147 n320 blocked reduction."""

from __future__ import annotations

from functools import lru_cache

import torch

import submission as sub


NAME = "e404_reduce320_block4_t768"
SHARED_BYTES = sub._E147_REDUCE320_SHARED_BYTES


@lru_cache(maxsize=1)
def kernel():
    source = (
        sub._E185_N176_BLOCK4_REDUCE_SOURCE
        .replace(
            "constexpr int N=176,TRI=N*(N+1)/2,B=4;",
            "constexpr int N=320,TRI=N*(N+1)/2,B=4;",
        )
        # 768 threads / G=2 cover 384 matvec rows.  The template's 48-row
        # trailing tile exactly matches 768/(16 column pairs).
        .replace("constexpr int G=4;", "constexpr int G=2;")
        .replace(sub._E185_N176_BLOCK4_REDUCE_NAME, NAME)
    )
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source, NAME), NAME)


@torch.no_grad()
def leaf(matrix: torch.Tensor):
    batch = matrix.shape[0]
    vectors = torch.empty_like(matrix)
    values = torch.empty((batch, 320), device=matrix.device)
    saved = torch.empty_like(matrix)
    diagonal = torch.empty_like(values)
    off_diagonal = torch.empty_like(values)
    timers = torch.empty((batch, 5), device=matrix.device, dtype=torch.int64)
    kernel().launch(
        (batch, 1, 1),
        (768, 1, 1),
        (matrix, saved, diagonal, off_diagonal, timers),
        shared_mem=SHARED_BYTES,
    )
    sub._e147_solve320_kernel().launch(
        (batch * 2, 1, 1),
        (512, 1, 1),
        (saved, diagonal, off_diagonal, vectors, values, timers),
        shared_mem=sub._E147_SOLVE320_SHARED_BYTES,
    )
    return sub._tensor_wy_backtransform_saved_(vectors, saved), values

