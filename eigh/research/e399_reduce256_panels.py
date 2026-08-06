"""Panel-width scan for the E208 direct n256 Householder reduction."""

from __future__ import annotations

from functools import lru_cache

import torch

import submission as sub


def kernel_source(panel: int, pairs: int = 16) -> tuple[str, str]:
    name = f"e399_reduce256_b{panel}_p{pairs}"
    rows = 1024 // pairs
    source = (
        sub._E185_N176_BLOCK4_REDUCE_SOURCE.replace(
            "constexpr int N=176,TRI=N*(N+1)/2,B=4;",
            f"constexpr int N=256,TRI=N*(N+1)/2,B={panel};",
        )
        .replace("__launch_bounds__(768,1)", "__launch_bounds__(1024,1)")
        .replace(sub._E185_N176_BLOCK4_REDUCE_NAME, name)
        .replace(
            "float total=tid<24?scratch[tid]:0.f;",
            "float total=tid<32?scratch[tid]:0.f;",
        )
        .replace(
            "total=tid<24?scratch[tid]:0.f;",
            "total=tid<32?scratch[tid]:0.f;",
        )
        .replace(
            "constexpr int PAIRS=16,ROWS=48;",
            f"constexpr int PAIRS={pairs},ROWS={rows};",
        )
    )
    return source, name


@lru_cache(maxsize=None)
def kernel(panel: int, pairs: int = 16):
    source, name = kernel_source(panel, pairs)
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source, name), name)


def shared_bytes(panel: int) -> int:
    return (
        256 * 257 // 2
        + 2 * panel * 256
        + 256
        + 32
        + 2 * panel
    ) * 4


@torch.no_grad()
def reduce(matrix: torch.Tensor, panel: int, pairs: int = 16):
    batch = matrix.shape[0]
    saved = torch.empty_like(matrix)
    diagonal = torch.empty((batch, 256), device=matrix.device)
    off_diagonal = torch.empty_like(diagonal)
    timers = torch.empty((batch, 5), device=matrix.device, dtype=torch.int64)
    kernel(panel, pairs).launch(
        (batch, 1, 1),
        (1024, 1, 1),
        (matrix, saved, diagonal, off_diagonal, timers),
        shared_mem=shared_bytes(panel),
    )
    return saved, diagonal, off_diagonal

