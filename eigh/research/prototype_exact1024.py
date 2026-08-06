"""Research-only whole-batch exact n1024 two-stage eigensolver.

The first implementation intentionally scales the proven n512 kernels with
minimal scheduling changes.  It establishes phase costs and numerical failure
modes before any cluster or persistent scheduling work.
"""

from __future__ import annotations

from functools import lru_cache

import torch
import triton
import triton.language as tl

import submission as sub


N = 1024
MAX_BLOCKS = 32
_B32_REDUCE_NAME = "research_band32_to_tri_n1024"
_B32_REDUCE_CLUSTER8_NAME = "research_band32_to_tri_n1024_cluster8"
_TRI_NAME = "research_tridiag_twisted1024"
_B32_BACK_NAME = "research_band32_back_n1024_w2c4"
_B32_BACK_SHARED_BYTES = 4 * 1025 * 4
_B32_REDUCE_PACKED_NAME = "research_band32_to_tri_n1024_packed_v"
_TRI_REPAIR_NAME = "research_tridiag1024_adjacent_mgs_cluster8"
_B16_REDUCE_NAME = "research_band16_to_tri_n1024_cluster8"
_B63_REDUCE_NAME = "research_band63_to_tri_n1024"
_B32_DUAL_CLUSTER8_NAME = "research_band32_to_tri_n1024_dual_cluster8"


_TRI_REPAIR_SOURCE = rf'''
#include <cuda_runtime.h>
#include <cooperative_groups.h>
namespace cg = cooperative_groups;

extern "C" __global__ __cluster_dims__(8, 1, 1)
__launch_bounds__(128, 1)
void {_TRI_REPAIR_NAME}(
    const float* __restrict__ input,
    const float* __restrict__ values,
    float* __restrict__ output,
    int batch,
    float gap_threshold) {{
  constexpr int N = 1024;
  constexpr int CLUSTER = 8;
  constexpr int ROWS = 128;
  cg::cluster_group cluster = cg::this_cluster();
  const int rank = cluster.block_rank();
  const int matrix = blockIdx.x >> 3;
  const int tid = threadIdx.x;
  const int row = rank * ROWS + tid;
  if (matrix >= batch) return;
  const long long base = (long long)matrix * N * N;
  __shared__ float warp_sum[4];
  __shared__ float local_dot;

  for (int column = tid; column < N; column += ROWS)
    output[base + (long long)row * N + column] =
        input[base + (long long)row * N + column];
  cluster.sync();

  const float span = values[(long long)matrix * N + N - 1]
      - values[(long long)matrix * N];
  for (int column = 1; column < N; ++column) {{
    const float gap = values[(long long)matrix * N + column]
        - values[(long long)matrix * N + column - 1];
    if (gap < gap_threshold * fmaxf(span, 1.0e-30f)) {{
      float dot = output[base + (long long)row * N + column - 1]
          * output[base + (long long)row * N + column];
      #pragma unroll
      for (int offset = 16; offset > 0; offset >>= 1)
        dot += __shfl_down_sync(0xffffffffu, dot, offset);
      if ((tid & 31) == 0) warp_sum[tid >> 5] = dot;
      __syncthreads();
      if (tid < 32) {{
        dot = tid < 4 ? warp_sum[tid] : 0.0f;
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1)
          dot += __shfl_down_sync(0xffffffffu, dot, offset);
        if (tid == 0) local_dot = dot;
      }}
      cluster.sync();
      if (rank == 0 && tid == 0) {{
        float total = 0.0f;
        #pragma unroll
        for (int owner = 0; owner < CLUSTER; ++owner)
          total += *cluster.map_shared_rank(&local_dot, owner);
        local_dot = total;
      }}
      cluster.sync();
      const float dot_all = *cluster.map_shared_rank(&local_dot, 0);
      const float inverse = rsqrtf(
          fmaxf(1.0f - dot_all * dot_all, 1.0e-12f));
      const long long current = base + (long long)row * N + column;
      output[current] = (
          output[current]
          - dot_all * output[current - 1]
      ) * inverse;
      cluster.sync();
    }}
  }}
}}
'''


@lru_cache(maxsize=1)
def _band32_reduce_kernel():
    source = (
        sub._OWNED_N256_COLUMN_BASE_SOURCE
        .replace("constexpr int n = 512;", "constexpr int n = 1024;")
        .replace("constexpr int bandwidth = 63;", "constexpr int bandwidth = 32;")
        .replace("constexpr int max_blocks = 9;", "constexpr int max_blocks = 32;")
        .replace("column_tiled_band_to_tridiagonal_512", _B32_REDUCE_NAME)
    )
    return sub.CUDAKernel(
        sub._fast_nvrtc_compile(source, _B32_REDUCE_NAME),
        _B32_REDUCE_NAME,
    )


@torch.no_grad()
def band32_to_tridiagonal(matrix: torch.Tensor, *, threads: int = 1024):
    output = matrix.clone()
    reflectors = torch.zeros(
        (matrix.shape[0], N, MAX_BLOCKS, 64),
        device=matrix.device,
        dtype=torch.float32,
    )
    _band32_reduce_kernel().launch(
        (matrix.shape[0], 1, 1),
        (threads, 1, 1),
        (output, reflectors),
    )
    return output, reflectors


@lru_cache(maxsize=1)
def _band32_reduce_packed_kernel():
    """Store each reflector at its physical support in an n-by-n buffer."""
    source = (
        sub._OWNED_N256_COLUMN_BASE_SOURCE
        .replace("constexpr int n = 512;", "constexpr int n = 1024;")
        .replace("constexpr int bandwidth = 63;", "constexpr int bandwidth = 32;")
        .replace("constexpr int max_blocks = 9;", "constexpr int max_blocks = 32;")
        .replace(
            "column_tiled_band_to_tridiagonal_512",
            _B32_REDUCE_PACKED_NAME,
        )
        .replace(
            "(long long)batch * n * max_blocks * storage_band;",
            "(long long)batch * n * n;",
        )
        .replace(
            "(long long)output_column * max_blocks * storage_band;",
            "(long long)output_column * n + first_support;",
        )
        .replace(
            "((long long)output_column * max_blocks + block)\n"
            "                        * storage_band;",
            "(long long)output_column * n + support_start;",
        )
    )
    return sub.CUDAKernel(
        sub._fast_nvrtc_compile(source, _B32_REDUCE_PACKED_NAME),
        _B32_REDUCE_PACKED_NAME,
    )


@torch.no_grad()
def band32_to_tridiagonal_packed(
    matrix: torch.Tensor, *, threads: int = 1024
):
    output = matrix.clone()
    reflectors = torch.empty_like(matrix)
    _band32_reduce_packed_kernel().launch(
        (matrix.shape[0], 1, 1),
        (threads, 1, 1),
        (output, reflectors),
    )
    return output, reflectors


@lru_cache(maxsize=1)
def _band32_reduce_cluster8_kernel():
    return _band32_reduce_cluster_kernel(8)


@lru_cache(maxsize=None)
def _band32_reduce_cluster_kernel(cluster_size: int):
    if cluster_size not in (2, 4, 8, 16):
        raise ValueError("cluster_size must be 2, 4, 8, or 16")
    shift = {2: 1, 4: 2, 8: 3, 16: 4}[cluster_size]
    name = f"research_band32_to_tri_n1024_cluster{cluster_size}"
    source = (
        sub._e150_n352_cluster2_source()
        .replace("constexpr int n = 352;", "constexpr int n = 1024;")
        .replace("constexpr int max_blocks = 11;", "constexpr int max_blocks = 32;")
        .replace(
            "__cluster_dims__(2, 1, 1)",
            f"__cluster_dims__({cluster_size}, 1, 1)",
        )
        .replace(
            "const int batch = blockIdx.x >> 1;",
            f"const int batch = blockIdx.x >> {shift};",
        )
        .replace("block += 2", f"block += {cluster_size}")
        .replace(sub._E150_N352_CLUSTER2_NAME, name)
    )
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source, name), name)


@torch.no_grad()
def band32_to_tridiagonal_cluster(
    matrix: torch.Tensor, *, cluster_size: int, threads: int = 512
):
    output = matrix.clone()
    reflectors = torch.zeros(
        (matrix.shape[0], N, MAX_BLOCKS, 64),
        device=matrix.device,
        dtype=torch.float32,
    )
    kernel = _band32_reduce_cluster_kernel(cluster_size)
    if cluster_size > 8:
        # Blackwell exposes cluster16 as a non-portable cluster size.  Keep
        # this research opt-in local to the experimental kernel.
        kernel.set_attribute(14, 1)
    kernel.launch(
        (matrix.shape[0] * cluster_size, 1, 1),
        (threads, 1, 1),
        (output, reflectors),
    )
    return output, reflectors


@torch.no_grad()
def band32_to_tridiagonal_cluster8(
    matrix: torch.Tensor, *, threads: int = 512
):
    output = matrix.clone()
    reflectors = torch.zeros(
        (matrix.shape[0], N, MAX_BLOCKS, 64),
        device=matrix.device,
        dtype=torch.float32,
    )
    _band32_reduce_cluster8_kernel().launch(
        (matrix.shape[0] * 8, 1, 1),
        (threads, 1, 1),
        (output, reflectors),
    )
    return output, reflectors


@lru_cache(maxsize=None)
def _band32_reduce_packed_cluster_kernel(cluster_size: int):
    if cluster_size not in (2, 4, 8, 16):
        raise ValueError("cluster_size must be 2, 4, 8, or 16")
    shift = {2: 1, 4: 2, 8: 3, 16: 4}[cluster_size]
    name = f"research_band32_to_tri_n1024_packed_cluster{cluster_size}"
    source = (
        sub._e150_n352_cluster2_source()
        .replace("constexpr int n = 352;", "constexpr int n = 1024;")
        .replace("constexpr int max_blocks = 11;", "constexpr int max_blocks = 32;")
        .replace(
            "__cluster_dims__(2, 1, 1)",
            f"__cluster_dims__({cluster_size}, 1, 1)",
        )
        .replace(
            "const int batch = blockIdx.x >> 1;",
            f"const int batch = blockIdx.x >> {shift};",
        )
        .replace("block += 2", f"block += {cluster_size}")
        .replace(sub._E150_N352_CLUSTER2_NAME, name)
        .replace(
            "(long long)batch * n * max_blocks * storage_band;",
            "(long long)batch * n * n;",
        )
        .replace(
            "(long long)output_column * max_blocks * storage_band;",
            "(long long)output_column * n + first_support;",
        )
        .replace(
            "((long long)output_column * max_blocks + block)\n"
            "                        * storage_band;",
            "(long long)output_column * n + support_start;",
        )
    )
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source, name), name)


@torch.no_grad()
def band32_to_tridiagonal_packed_cluster(
    matrix: torch.Tensor,
    *,
    cluster_size: int,
    threads: int = 512,
):
    output = matrix.clone()
    reflectors = torch.empty_like(matrix)
    kernel = _band32_reduce_packed_cluster_kernel(cluster_size)
    if cluster_size > 8:
        kernel.set_attribute(14, 1)
    kernel.launch(
        (matrix.shape[0] * cluster_size, 1, 1),
        (threads, 1, 1),
        (output, reflectors),
    )
    return output, reflectors


@lru_cache(maxsize=None)
def _band63_reduce_cluster_kernel(cluster_size: int):
    """Use 63-row bulges to trade tile work for half as many chase stages."""
    if cluster_size not in (2, 4, 8, 16):
        raise ValueError("cluster_size must be 2, 4, 8, or 16")
    shift = {2: 1, 4: 2, 8: 3, 16: 4}[cluster_size]
    name = f"{_B63_REDUCE_NAME}_cluster{cluster_size}"
    source = (
        sub._e150_n352_cluster2_source()
        .replace("constexpr int n = 352;", "constexpr int n = 1024;")
        .replace("constexpr int bandwidth = 32;", "constexpr int bandwidth = 63;")
        .replace("constexpr int max_blocks = 11;", "constexpr int max_blocks = 17;")
        .replace(
            "__cluster_dims__(2, 1, 1)",
            f"__cluster_dims__({cluster_size}, 1, 1)",
        )
        .replace(
            "const int batch = blockIdx.x >> 1;",
            f"const int batch = blockIdx.x >> {shift};",
        )
        .replace("block += 2", f"block += {cluster_size}")
        .replace(sub._E150_N352_CLUSTER2_NAME, name)
    )
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source, name), name)


@torch.no_grad()
def band63_to_tridiagonal_cluster(
    matrix: torch.Tensor, *, cluster_size: int, threads: int = 512
):
    output = matrix.clone()
    reflectors = torch.empty(
        (matrix.shape[0], N, 17, 64),
        device=matrix.device,
        dtype=torch.float32,
    )
    kernel = _band63_reduce_cluster_kernel(cluster_size)
    if cluster_size > 8:
        kernel.set_attribute(14, 1)
    kernel.launch(
        (matrix.shape[0] * cluster_size, 1, 1),
        (threads, 1, 1),
        (output, reflectors),
    )
    return output, reflectors


@lru_cache(maxsize=1)
def _band32_reduce_dual_cluster8_kernel():
    """Scale the promoted n512 two-block warp schedule to n1024."""
    source = (
        sub._e214_n512_cluster8_source()
        .replace("constexpr int n = 512;", "constexpr int n = 1024;")
        .replace("constexpr int max_blocks = 16;", "constexpr int max_blocks = 32;")
        .replace(sub._E214_N512_CLUSTER8_NAME, _B32_DUAL_CLUSTER8_NAME)
    )
    return sub.CUDAKernel(
        sub._fast_nvrtc_compile(source, _B32_DUAL_CLUSTER8_NAME),
        _B32_DUAL_CLUSTER8_NAME,
    )


@torch.no_grad()
def band32_to_tridiagonal_dual_cluster8(matrix: torch.Tensor):
    output = matrix.clone()
    reflectors = torch.empty(
        (matrix.shape[0], N, 32, 64),
        device=matrix.device,
        dtype=torch.float32,
    )
    _band32_reduce_dual_cluster8_kernel().launch(
        (matrix.shape[0] * 8, 1, 1),
        (512, 1, 1),
        (output, reflectors),
    )
    return output, reflectors


@lru_cache(maxsize=1)
def _band16_reduce_kernel():
    source = (
        sub._BAND16_REDUCTION_SOURCE
        .replace("constexpr int N = 512;", "constexpr int N = 1024;")
        .replace("constexpr int MAX_BLOCKS = 32;", "constexpr int MAX_BLOCKS = 64;")
        .replace("void band16_cluster8_t256(", f"void {_B16_REDUCE_NAME}(")
    )
    return sub.CUDAKernel(
        sub._fast_nvrtc_compile(source, _B16_REDUCE_NAME),
        _B16_REDUCE_NAME,
    )


@torch.no_grad()
def band16_to_tridiagonal(matrix: torch.Tensor):
    output = matrix.clone()
    reflectors = torch.empty_like(matrix)
    _band16_reduce_kernel().launch(
        (matrix.shape[0] * 8, 1, 1),
        (256, 1, 1),
        (output, reflectors),
    )
    return output, reflectors


@lru_cache(maxsize=1)
def _tridiag_kernel():
    source = (
        sub._TRIDIAG_TWISTED512_SOURCE
        .replace("constexpr int N = 512;", "constexpr int N = 1024;")
        .replace("__launch_bounds__(512, 1)", "__launch_bounds__(1024, 1)")
        .replace("tridiag_twisted512", _TRI_NAME)
    )
    return sub.CUDAKernel(
        sub._fast_nvrtc_compile(source, _TRI_NAME), _TRI_NAME
    )


@torch.no_grad()
def tridiag_twisted(matrix: torch.Tensor):
    batch = matrix.shape[0]
    vectors = torch.empty_like(matrix)
    values = torch.empty((batch, N), device=matrix.device)
    workspace = torch.empty_like(matrix)
    _tridiag_kernel().launch(
        (batch, 1, 1),
        (N, 1, 1),
        (matrix, vectors, values, workspace),
    )
    return vectors, values


@lru_cache(maxsize=None)
def _active128_panel_kernel(index: int):
    if index not in (4, 5, 6, 7, 8):
        raise ValueError("128-column n1024 panel index must be in [4,8]")
    name = sub._N1024_GAU_PANEL_NAMES[index]
    image = sub._fast_nvrtc_compile(sub._N1024_GAU_PANEL_SOURCE, name)
    return sub.CUDAKernel(image, name)


@torch.no_grad()
def _factor_active128_panel(
    h: torch.Tensor,
    tau: torch.Tensor,
    *,
    index: int,
    offset: int,
    active_cols: int,
):
    batch = h.shape[0]
    rows = N - offset
    width = 128
    v32 = torch.empty(
        (batch, width, rows), device=h.device, dtype=torch.float32
    ).transpose(1, 2)
    v16 = torch.empty(
        (batch, width, rows), device=h.device, dtype=torch.float16
    ).transpose(1, 2)
    _active128_panel_kernel(index).launch(
        (batch * 2, 1, 1),
        (256, 1, 1),
        (
            h[:, offset:, offset : offset + width],
            h[:, offset:, offset : offset + width],
            tau[:, offset : offset + width],
            v32,
            v16,
        ),
        shared_mem=(rows * (width // 2) + width) * 4 + width * 8,
    )
    gram = torch.bmm(v16.mT, v16, out_dtype=torch.float32)
    triangular = torch.empty_like(gram)
    sub._n352_gau_t_kernels()[0].launch(
        (batch * 2, 1, 1),
        (512, 1, 1),
        (gram, tau[:, offset : offset + width], triangular, tau.stride(0)),
        shared_mem=36864,
    )
    middle = gram[:, 64:, :64] @ triangular[:, :64, :64]
    torch.baddbmm(
        triangular[:, 64:, :64],
        triangular[:, 64:, 64:],
        middle,
        beta=0.0,
        alpha=-1.0,
        out=triangular[:, 64:, :64],
    )
    if offset + width < active_cols:
        trailing = h[:, offset:, offset + width : active_cols]
        projection = v32.mT @ trailing
        transformed = triangular @ projection
        torch.baddbmm(
            trailing,
            v16,
            transformed.half(),
            beta=1.0,
            alpha=-1.0,
            out=trailing,
            out_dtype=torch.float32,
        )
    return v32, triangular


@torch.no_grad()
def compact_wy_complete_1024_active(
    matrix: torch.Tensor, *, complete: bool = True
) -> torch.Tensor:
    """Research thin/complete QR for 512/640/768 active n1024 columns."""
    batch, rows, active_cols = matrix.shape
    if rows != N or active_cols not in (512, 640, 768):
        raise ValueError("expected (batch,1024,{512,640,768})")
    h = torch.empty((batch, N, N), device=matrix.device)
    h[:, :, :active_cols] = matrix
    tau = torch.empty((batch, N), device=matrix.device)
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("high")
    try:
        first = sub._factor_pair(None, h, tau, 0, 0, active_cols)
        second = sub._factor_pair(None, h, tau, 2, 192, active_cols)
        nodes = list(first[2] + second[2])
        for offset in range(384, active_cols, 128):
            index = 4 + (offset - 384) // 128
            reflector, triangular = _factor_active128_panel(
                h,
                tau,
                index=index,
                offset=offset,
                active_cols=active_cols,
            )
            nodes.append((offset, reflector, triangular))

        width = N if complete else active_cols
        result = torch.eye(N, device=matrix.device)[:, :width]
        result = result.expand(batch, -1, -1).clone()
        for offset, reflector, triangular in reversed(nodes):
            active = result[:, offset:, :]
            active -= reflector @ (
                triangular.mT @ (reflector.mT @ active)
            )
        return result
    finally:
        torch.set_float32_matmul_precision(previous)


@lru_cache(maxsize=1)
def _tridiag_repair_kernel():
    return sub.CUDAKernel(
        sub._fast_nvrtc_compile(_TRI_REPAIR_SOURCE, _TRI_REPAIR_NAME),
        _TRI_REPAIR_NAME,
    )


@torch.no_grad()
def repair_tridiag_vectors(
    vectors: torch.Tensor,
    values: torch.Tensor,
    *,
    gap: float = 1.0e-4,
):
    output = torch.empty_like(vectors)
    _tridiag_repair_kernel().launch(
        (vectors.shape[0] * 8, 1, 1),
        (128, 1, 1),
        (vectors, values, output, vectors.shape[0], float(gap)),
    )
    return output


def _band32_back_source() -> str:
    source = (
        sub._e095_band32_back_source()
        .replace("constexpr int N = 512;", "constexpr int N = 1024;")
        .replace("constexpr int MAX_BLOCKS = 16;", "constexpr int MAX_BLOCKS = 32;")
        .replace("constexpr int PITCH = 513;", "constexpr int PITCH = 1025;")
        .replace("constexpr int CTAS = 256;", "constexpr int CTAS = 512;")
        .replace(sub._E095_B32_BACK_NAME, _B32_BACK_NAME)
    )
    source = sub._pipeline_band_back_source(
        source, prefetch_reflector=False, xor_reduce=True
    )


def _band32_back_tiled_source(cols: int, threads: int) -> tuple[str, str]:
    if cols % (threads // 32):
        raise ValueError("cols must be a multiple of the warp count")
    warps = threads // 32
    waves = cols // warps
    ctas = N // cols
    name = f"research_band32_back_n1024_c{cols}_t{threads}"
    source = (
        sub._e095_band32_back_source()
        .replace("constexpr int N = 512;", "constexpr int N = 1024;")
        .replace("constexpr int MAX_BLOCKS = 16;", "constexpr int MAX_BLOCKS = 32;")
        .replace("constexpr int PITCH = 513;", "constexpr int PITCH = 1025;")
        .replace("constexpr int COLS = 2;", f"constexpr int COLS = {cols};")
        .replace("constexpr int CTAS = 256;", f"constexpr int CTAS = {ctas};")
        .replace("__launch_bounds__(64, 1)", f"__launch_bounds__({threads}, 1)")
        .replace(
            "for (int wave = 0; wave < 1; ++wave)",
            f"for (int wave = 0; wave < {waves}; ++wave)",
        )
        .replace(
            "const int local_col = group;",
            f"const int local_col = wave * {warps} + group;",
        )
        .replace(sub._E095_B32_BACK_NAME, name)
    )
    return sub._pipeline_band_back_source(
        source, prefetch_reflector=False, xor_reduce=True
    ), name


@lru_cache(maxsize=None)
def _band32_back_tiled_kernel(cols: int, threads: int):
    source, name = _band32_back_tiled_source(cols, threads)
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source, name), name)


@torch.no_grad()
def band32_backtransform_tiled(
    vectors: torch.Tensor,
    reflectors: torch.Tensor,
    *,
    cols: int,
    threads: int = 256,
):
    output = torch.empty_like(vectors)
    _band32_back_tiled_kernel(cols, threads).launch(
        (vectors.shape[0] * (N // cols), 1, 1),
        (threads, 1, 1),
        (vectors, output, reflectors),
        shared_mem=cols * 1025 * 4,
    )
    return output


def _band32_back_packed_tiled_source(
    cols: int, threads: int
) -> tuple[str, str]:
    source, old_name = _band32_back_tiled_source(cols, threads)
    name = f"research_band32_back_n1024_packed_c{cols}_t{threads}"
    source = (
        source.replace(old_name, name)
        .replace(
            "(long long)matrix * N * MAX_BLOCKS * 64;",
            "(long long)matrix * N * N;",
        )
        .replace(
            "((long long)column * MAX_BLOCKS + block) * 64\n"
            "                    + lane16",
            "(long long)column * N + support + lane16",
        )
    )
    return source, name


@lru_cache(maxsize=None)
def _band32_back_packed_tiled_kernel(cols: int, threads: int):
    source, name = _band32_back_packed_tiled_source(cols, threads)
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source, name), name)


@torch.no_grad()
def band32_backtransform_packed_tiled(
    vectors: torch.Tensor,
    reflectors: torch.Tensor,
    *,
    cols: int,
    threads: int = 256,
):
    output = torch.empty_like(vectors)
    _band32_back_packed_tiled_kernel(cols, threads).launch(
        (vectors.shape[0] * (N // cols), 1, 1),
        (threads, 1, 1),
        (vectors, output, reflectors),
        shared_mem=cols * 1025 * 4,
    )
    return output


@triton.jit
def _build_band32_wy_factors_kernel(
    reflectors,
    factors,
    n: tl.constexpr,
    bandwidth: tl.constexpr,
    max_blocks: tl.constexpr,
    window: tl.constexpr,
    block_rows: tl.constexpr,
    window_count: tl.constexpr,
    packed_reflectors: tl.constexpr,
):
    batch = tl.program_id(0)
    window_id = tl.program_id(1)
    spatial_block = tl.program_id(2)
    local_row = tl.arange(0, block_rows)
    rank = tl.arange(0, window)
    high_column = n - 3 - window_id * window
    column = high_column - rank
    block_count = (
        n - column - 2 + bandwidth - 1
    ) // bandwidth
    active = (column >= 0) & (spatial_block < block_count)
    union_start = high_column - window + 2 + spatial_block * bandwidth
    reflector_lane = (
        local_row[:, None] - (window - 1 - rank[None, :])
    )
    support = column[None, :] + 1 + spatial_block * bandwidth
    reflector_mask = (
        active[None, :]
        & (reflector_lane >= 0)
        & (reflector_lane < bandwidth)
        & (support + reflector_lane < n)
    )
    if packed_reflectors:
        reflector_address = (
            reflectors
            + batch * n * n
            + column[None, :] * n
            + support
            + reflector_lane
        )
    else:
        reflector_address = (
            reflectors
            + batch * n * max_blocks * 64
            + (column[None, :] * max_blocks + spatial_block) * 64
            + reflector_lane
        )
    vectors = tl.load(
        reflector_address,
        mask=reflector_mask,
        other=0.0,
    )
    gram = tl.dot(tl.trans(vectors), vectors, input_precision="ieee")
    row = rank[:, None]
    col = rank[None, :]
    triangular = tl.where(
        (row == col) & active[:, None], 2.0, 0.0
    ).to(tl.float32)
    for current_column in tl.static_range(1, window):
        gram_column = tl.sum(
            tl.where(col == current_column, gram, 0.0), axis=1
        )
        overlap = tl.sum(
            tl.where(
                col < current_column,
                triangular * gram_column[None, :],
                0.0,
            ),
            axis=1,
        )
        triangular = tl.where(
            (col == current_column) & (row < current_column),
            (-2.0 * overlap)[:, None],
            triangular,
        )
    factor_base = (
        (batch * window_count + window_id) * max_blocks
        + spatial_block
    ) * window * window
    tl.store(
        factors + factor_base + row * window + col,
        triangular,
    )


@triton.jit
def _band32_backtransform_precomputed_wy_kernel(
    q,
    reflectors,
    factors,
    n: tl.constexpr,
    bandwidth: tl.constexpr,
    max_blocks: tl.constexpr,
    window: tl.constexpr,
    block_rows: tl.constexpr,
    block_cols: tl.constexpr,
    window_count: tl.constexpr,
    projection_tf32x3: tl.constexpr,
    middle_tf32x3: tl.constexpr,
    update_tf32x3: tl.constexpr,
    packed_reflectors: tl.constexpr,
):
    batch = tl.program_id(0)
    column_tile = tl.program_id(1)
    local_row = tl.arange(0, block_rows)
    rank = tl.arange(0, window)
    columns = column_tile * block_cols + tl.arange(0, block_cols)
    column_mask = columns < n
    q_base = batch * n * n

    for window_id in tl.range(0, window_count):
        high_column = n - 3 - window_id * window
        low_column = tl.maximum(0, high_column - window + 1)
        block_limit = (
            n - low_column - 2 + bandwidth - 1
        ) // bandwidth
        for spatial_block in tl.range(0, block_limit):
            column = high_column - rank
            block_count = (
                n - column - 2 + bandwidth - 1
            ) // bandwidth
            active = (column >= 0) & (spatial_block < block_count)
            union_start = (
                high_column - window + 2
                + spatial_block * bandwidth
            )
            reflector_lane = (
                local_row[:, None]
                - (window - 1 - rank[None, :])
            )
            support = (
                column[None, :] + 1 + spatial_block * bandwidth
            )
            reflector_mask = (
                active[None, :]
                & (reflector_lane >= 0)
                & (reflector_lane < bandwidth)
                & (support + reflector_lane < n)
            )
            if packed_reflectors:
                reflector_address = (
                    reflectors
                    + batch * n * n
                    + column[None, :] * n
                    + support
                    + reflector_lane
                )
            else:
                reflector_address = (
                    reflectors
                    + batch * n * max_blocks * 64
                    + (column[None, :] * max_blocks + spatial_block) * 64
                    + reflector_lane
                )
            vectors = tl.load(
                reflector_address,
                mask=reflector_mask,
                other=0.0,
            )
            factor_base = (
                (batch * window_count + window_id) * max_blocks
                + spatial_block
            ) * window * window
            factor_row = rank[:, None]
            factor_col = rank[None, :]
            triangular = tl.load(
                factors
                + factor_base
                + factor_row * window
                + factor_col
            )
            rows = union_start + local_row
            row_mask = (rows >= 0) & (rows < n)
            tile = tl.load(
                q + q_base + rows[:, None] * n + columns[None, :],
                mask=row_mask[:, None] & column_mask[None, :],
                other=0.0,
            )
            if projection_tf32x3:
                projection = tl.dot(
                    tl.trans(vectors), tile, input_precision="tf32x3"
                )
            else:
                projection = tl.dot(
                    tl.trans(vectors), tile, input_precision="tf32"
                )
            if middle_tf32x3:
                transformed = tl.dot(
                    tl.trans(triangular),
                    projection,
                    input_precision="tf32x3",
                )
            else:
                transformed = tl.dot(
                    tl.trans(triangular),
                    projection,
                    input_precision="tf32",
                )
            if update_tf32x3:
                tile -= tl.dot(
                    vectors, transformed, input_precision="tf32x3"
                )
            else:
                tile -= tl.dot(
                    vectors, transformed, input_precision="tf32"
                )
            tl.store(
                q + q_base + rows[:, None] * n + columns[None, :],
                tile,
                mask=row_mask[:, None] & column_mask[None, :],
            )


@torch.no_grad()
def band32_backtransform_precomputed_wy(
    vectors: torch.Tensor,
    reflectors: torch.Tensor,
    *,
    use_tf32x3: bool = True,
    precision_pattern: tuple[bool, bool, bool] | None = None,
):
    window = 32
    window_count = (N - 2 + window - 1) // window
    factors = torch.empty(
        (
            vectors.shape[0],
            window_count,
            MAX_BLOCKS,
            window,
            window,
        ),
        device=vectors.device,
        dtype=torch.float32,
    )
    _build_band32_wy_factors_kernel[
        (vectors.shape[0], window_count, MAX_BLOCKS)
    ](
        reflectors,
        factors,
        n=N,
        bandwidth=32,
        max_blocks=MAX_BLOCKS,
        window=window,
        block_rows=64,
        window_count=window_count,
        packed_reflectors=True,
        num_warps=4,
        num_stages=1,
    )
    output = vectors.clone()
    if precision_pattern is None:
        precision_pattern = (use_tf32x3,) * 3
    _band32_backtransform_precomputed_wy_kernel[
        (vectors.shape[0], triton.cdiv(N, 32))
    ](
        output,
        reflectors,
        factors,
        n=N,
        bandwidth=32,
        max_blocks=MAX_BLOCKS,
        window=window,
        block_rows=64,
        block_cols=32,
        window_count=window_count,
        projection_tf32x3=precision_pattern[0],
        middle_tf32x3=precision_pattern[1],
        update_tf32x3=precision_pattern[2],
        packed_reflectors=True,
        num_warps=4,
        num_stages=1,
    )
    return output


@torch.no_grad()
def band32_backtransform_precomputed_wy_n1024_tuned(
    vectors: torch.Tensor,
    reflectors: torch.Tensor,
    *,
    precision_pattern: tuple[bool, bool, bool],
    window: int,
    block_cols: int,
    num_warps: int,
    packed_reflectors: bool,
    factor_warps: int = 4,
):
    """Tuning wrapper for the n1024 sparse compact-WY replay.

    The original n1024 wrapper unconditionally interpreted reflectors as a
    packed n-by-n array.  Making the layout explicit prevents silently using
    the packed addressing on the larger ``n*max_blocks*64`` reduction output
    and lets the cluster reduction feed replay without a conversion kernel.
    """
    n = 1024
    max_blocks = 32
    block_rows = triton.next_power_of_2(32 + window - 1)
    window_count = (n - 2 + window - 1) // window
    factors = torch.empty(
        (
            vectors.shape[0],
            window_count,
            max_blocks,
            window,
            window,
        ),
        device=vectors.device,
        dtype=torch.float32,
    )
    _build_band32_wy_factors_kernel[
        (vectors.shape[0], window_count, max_blocks)
    ](
        reflectors,
        factors,
        n=n,
        bandwidth=32,
        max_blocks=max_blocks,
        window=window,
        block_rows=block_rows,
        window_count=window_count,
        packed_reflectors=packed_reflectors,
        num_warps=factor_warps,
        num_stages=1,
    )
    output = vectors.clone()
    _band32_backtransform_precomputed_wy_kernel[
        (vectors.shape[0], triton.cdiv(n, block_cols))
    ](
        output,
        reflectors,
        factors,
        n=n,
        bandwidth=32,
        max_blocks=max_blocks,
        window=window,
        block_rows=block_rows,
        block_cols=block_cols,
        window_count=window_count,
        projection_tf32x3=precision_pattern[0],
        middle_tf32x3=precision_pattern[1],
        update_tf32x3=precision_pattern[2],
        packed_reflectors=packed_reflectors,
        num_warps=num_warps,
        num_stages=1,
    )
    return output


@torch.no_grad()
def band_backtransform_precomputed_wy_n1024_tuned(
    vectors: torch.Tensor,
    reflectors: torch.Tensor,
    *,
    bandwidth: int,
    max_blocks: int,
    precision_pattern: tuple[bool, bool, bool],
    window: int,
    block_cols: int,
    num_warps: int,
):
    """Generic research replay for bandwidth experiments up to 64 rows."""
    n = 1024
    block_rows = triton.next_power_of_2(bandwidth + window - 1)
    window_count = (n - 2 + window - 1) // window
    factors = torch.empty(
        (
            vectors.shape[0],
            window_count,
            max_blocks,
            window,
            window,
        ),
        device=vectors.device,
        dtype=torch.float32,
    )
    _build_band32_wy_factors_kernel[
        (vectors.shape[0], window_count, max_blocks)
    ](
        reflectors,
        factors,
        n=n,
        bandwidth=bandwidth,
        max_blocks=max_blocks,
        window=window,
        block_rows=block_rows,
        window_count=window_count,
        packed_reflectors=False,
        num_warps=4,
        num_stages=1,
    )
    output = vectors.clone()
    _band32_backtransform_precomputed_wy_kernel[
        (vectors.shape[0], triton.cdiv(n, block_cols))
    ](
        output,
        reflectors,
        factors,
        n=n,
        bandwidth=bandwidth,
        max_blocks=max_blocks,
        window=window,
        block_rows=block_rows,
        block_cols=block_cols,
        window_count=window_count,
        projection_tf32x3=precision_pattern[0],
        middle_tf32x3=precision_pattern[1],
        update_tf32x3=precision_pattern[2],
        packed_reflectors=False,
        num_warps=num_warps,
        num_stages=1,
    )
    return output


@torch.no_grad()
def band32_backtransform_precomputed_wy_n512(
    vectors: torch.Tensor,
    reflectors: torch.Tensor,
    *,
    precision_pattern: tuple[bool, bool, bool],
):
    n = 512
    max_blocks = 16
    window = 32
    window_count = (n - 2 + window - 1) // window
    factors = torch.empty(
        (
            vectors.shape[0],
            window_count,
            max_blocks,
            window,
            window,
        ),
        device=vectors.device,
        dtype=torch.float32,
    )
    _build_band32_wy_factors_kernel[
        (vectors.shape[0], window_count, max_blocks)
    ](
        reflectors,
        factors,
        n=n,
        bandwidth=32,
        max_blocks=max_blocks,
        window=window,
        block_rows=64,
        window_count=window_count,
        packed_reflectors=False,
        num_warps=4,
        num_stages=1,
    )
    output = vectors.clone()
    _band32_backtransform_precomputed_wy_kernel[
        (vectors.shape[0], triton.cdiv(n, 32))
    ](
        output,
        reflectors,
        factors,
        n=n,
        bandwidth=32,
        max_blocks=max_blocks,
        window=window,
        block_rows=64,
        block_cols=32,
        window_count=window_count,
        projection_tf32x3=precision_pattern[0],
        middle_tf32x3=precision_pattern[1],
        update_tf32x3=precision_pattern[2],
        packed_reflectors=False,
        num_warps=4,
        num_stages=1,
    )
    return output


@torch.no_grad()
def band32_backtransform_precomputed_wy_n512_tuned(
    vectors: torch.Tensor,
    reflectors: torch.Tensor,
    *,
    precision_pattern: tuple[bool, bool, bool],
    window: int,
    block_cols: int,
    num_warps: int,
):
    """Tuning wrapper for n512 WY window/column tile exploration."""
    n = 512
    max_blocks = 16
    block_rows = triton.next_power_of_2(32 + window - 1)
    window_count = (n - 2 + window - 1) // window
    factors = torch.empty(
        (
            vectors.shape[0],
            window_count,
            max_blocks,
            window,
            window,
        ),
        device=vectors.device,
        dtype=torch.float32,
    )
    _build_band32_wy_factors_kernel[
        (vectors.shape[0], window_count, max_blocks)
    ](
        reflectors,
        factors,
        n=n,
        bandwidth=32,
        max_blocks=max_blocks,
        window=window,
        block_rows=block_rows,
        window_count=window_count,
        packed_reflectors=False,
        num_warps=4,
        num_stages=1,
    )
    output = vectors.clone()
    _band32_backtransform_precomputed_wy_kernel[
        (vectors.shape[0], triton.cdiv(n, block_cols))
    ](
        output,
        reflectors,
        factors,
        n=n,
        bandwidth=32,
        max_blocks=max_blocks,
        window=window,
        block_rows=block_rows,
        block_cols=block_cols,
        window_count=window_count,
        projection_tf32x3=precision_pattern[0],
        middle_tf32x3=precision_pattern[1],
        update_tf32x3=precision_pattern[2],
        packed_reflectors=False,
        num_warps=num_warps,
        num_stages=1,
    )
    return output


@triton.jit
def _build_band32_wy_y_kernel_n512(
    reflectors,
    y_factors,
    window: tl.constexpr,
    block_rows: tl.constexpr,
    window_count: tl.constexpr,
    store_fp16: tl.constexpr,
):
    n: tl.constexpr = 512
    bandwidth: tl.constexpr = 32
    max_blocks: tl.constexpr = 16
    batch = tl.program_id(0)
    window_id = tl.program_id(1)
    spatial_block = tl.program_id(2)
    local_row = tl.arange(0, block_rows)
    rank = tl.arange(0, window)
    high_column = n - 3 - window_id * window
    column = high_column - rank
    block_count = (n - column - 2 + bandwidth - 1) // bandwidth
    active = (column >= 0) & (spatial_block < block_count)
    reflector_lane = local_row[:, None] - (window - 1 - rank[None, :])
    support = column[None, :] + 1 + spatial_block * bandwidth
    reflector_mask = (
        active[None, :]
        & (reflector_lane >= 0)
        & (reflector_lane < bandwidth)
        & (support + reflector_lane < n)
    )
    reflector_address = (
        reflectors
        + batch * n * max_blocks * 64
        + (column[None, :] * max_blocks + spatial_block) * 64
        + reflector_lane
    )
    vectors = tl.load(reflector_address, mask=reflector_mask, other=0.0)
    gram = tl.dot(tl.trans(vectors), vectors, input_precision="ieee")
    row = rank[:, None]
    col = rank[None, :]
    triangular = tl.where(
        (row == col) & active[:, None], 2.0, 0.0
    ).to(tl.float32)
    for current_column in tl.static_range(1, window):
        gram_column = tl.sum(
            tl.where(col == current_column, gram, 0.0), axis=1
        )
        overlap = tl.sum(
            tl.where(
                col < current_column,
                triangular * gram_column[None, :],
                0.0,
            ),
            axis=1,
        )
        triangular = tl.where(
            (col == current_column) & (row < current_column),
            (-2.0 * overlap)[:, None],
            triangular,
        )
    y = tl.dot(vectors, tl.trans(triangular), input_precision="tf32x3")
    y_base = (
        (batch * window_count + window_id) * max_blocks + spatial_block
    ) * block_rows * window
    y_row = local_row[:, None]
    y_col = rank[None, :]
    if store_fp16:
        tl.store(y_factors + y_base + y_row * window + y_col, y.to(tl.float16))
    else:
        tl.store(y_factors + y_base + y_row * window + y_col, y)


@triton.jit
def _band32_backtransform_precomputed_y_kernel_n512(
    q,
    reflectors,
    y_factors,
    window: tl.constexpr,
    block_rows: tl.constexpr,
    block_cols: tl.constexpr,
    window_count: tl.constexpr,
):
    n: tl.constexpr = 512
    bandwidth: tl.constexpr = 32
    max_blocks: tl.constexpr = 16
    batch = tl.program_id(0)
    column_tile = tl.program_id(1)
    local_row = tl.arange(0, block_rows)
    rank = tl.arange(0, window)
    columns = column_tile * block_cols + tl.arange(0, block_cols)
    column_mask = columns < n
    q_base = batch * n * n
    for window_id in tl.range(0, window_count):
        high_column = n - 3 - window_id * window
        low_column = tl.maximum(0, high_column - window + 1)
        block_limit = (n - low_column - 2 + bandwidth - 1) // bandwidth
        for spatial_block in tl.range(0, block_limit):
            column = high_column - rank
            block_count = (n - column - 2 + bandwidth - 1) // bandwidth
            active = (column >= 0) & (spatial_block < block_count)
            union_start = high_column - window + 2 + spatial_block * bandwidth
            reflector_lane = local_row[:, None] - (window - 1 - rank[None, :])
            support = column[None, :] + 1 + spatial_block * bandwidth
            reflector_mask = (
                active[None, :]
                & (reflector_lane >= 0)
                & (reflector_lane < bandwidth)
                & (support + reflector_lane < n)
            )
            reflector_address = (
                reflectors
                + batch * n * max_blocks * 64
                + (column[None, :] * max_blocks + spatial_block) * 64
                + reflector_lane
            )
            vectors = tl.load(reflector_address, mask=reflector_mask, other=0.0)
            y_base = (
                (batch * window_count + window_id) * max_blocks + spatial_block
            ) * block_rows * window
            y = tl.load(
                y_factors
                + y_base
                + local_row[:, None] * window
                + rank[None, :]
            )
            rows = union_start + local_row
            row_mask = (rows >= 0) & (rows < n)
            tile = tl.load(
                q + q_base + rows[:, None] * n + columns[None, :],
                mask=row_mask[:, None] & column_mask[None, :],
                other=0.0,
            )
            projection = tl.dot(
                tl.trans(vectors), tile, input_precision="tf32x3"
            )
            tile -= tl.dot(y, projection, input_precision="tf32x3")
            tl.store(
                q + q_base + rows[:, None] * n + columns[None, :],
                tile,
                mask=row_mask[:, None] & column_mask[None, :],
            )


@torch.no_grad()
def band32_backtransform_precomputed_y_n512(
    vectors: torch.Tensor,
    reflectors: torch.Tensor,
    *,
    window: int = 32,
    block_cols: int = 64,
    num_warps: int = 8,
    store_fp16: bool = False,
):
    n = 512
    max_blocks = 16
    block_rows = triton.next_power_of_2(32 + window - 1)
    window_count = (n - 2 + window - 1) // window
    dtype = torch.float16 if store_fp16 else torch.float32
    y_factors = torch.empty(
        (
            vectors.shape[0],
            window_count,
            max_blocks,
            block_rows,
            window,
        ),
        device=vectors.device,
        dtype=dtype,
    )
    _build_band32_wy_y_kernel_n512[
        (vectors.shape[0], window_count, max_blocks)
    ](
        reflectors,
        y_factors,
        window=window,
        block_rows=block_rows,
        window_count=window_count,
        store_fp16=store_fp16,
        num_warps=4,
        num_stages=1,
    )
    output = vectors.clone()
    _band32_backtransform_precomputed_y_kernel_n512[
        (vectors.shape[0], triton.cdiv(n, block_cols))
    ](
        output,
        reflectors,
        y_factors,
        window=window,
        block_rows=block_rows,
        block_cols=block_cols,
        window_count=window_count,
        num_warps=num_warps,
        num_stages=1,
    )
    return output


@triton.jit
def _band32_backtransform_compact_wy_kernel(
    q,
    reflectors,
    n: tl.constexpr,
    bandwidth: tl.constexpr,
    max_blocks: tl.constexpr,
    window: tl.constexpr,
    block_rows: tl.constexpr,
    block_cols: tl.constexpr,
    window_count: tl.constexpr,
    use_tf32x3: tl.constexpr,
):
    """Replay exact reflector order in windowed compact-WY form.

    Programs own disjoint eigenvector-column tiles.  Inside a sweep window,
    grouping equal spatial block IDs is an exact topological reordering:
    overlapping block ``k-1`` reflectors precede block ``k``, while all other
    moved pairs have disjoint support and commute.
    """

    batch = tl.program_id(0)
    column_tile = tl.program_id(1)
    local_row = tl.arange(0, block_rows)
    rank = tl.arange(0, window)
    columns = column_tile * block_cols + tl.arange(0, block_cols)
    column_mask = columns < n
    reflector_base = batch * n * max_blocks * 64
    q_base = batch * n * n

    for window_id in tl.range(0, window_count):
        high_column = n - 3 - window_id * window
        # Equal-k groups must be visited from low to high k to preserve every
        # cross-block dependency in the original descending-column order.
        for spatial_block in tl.range(0, max_blocks):
            column = high_column - rank
            block_count = (n - column - 2 + bandwidth - 1) // bandwidth
            active = (column >= 0) & (spatial_block < block_count)
            union_start = (
                high_column - window + 2 + spatial_block * bandwidth
            )
            reflector_lane = (
                local_row[:, None] - (window - 1 - rank[None, :])
            )
            reflector_mask = (
                active[None, :]
                & (reflector_lane >= 0)
                & (reflector_lane < bandwidth)
            )
            vectors = tl.load(
                reflectors
                + reflector_base
                + (
                    column[None, :] * max_blocks + spatial_block
                )
                * 64
                + reflector_lane,
                mask=reflector_mask,
                other=0.0,
            )

            # H_0 ... H_j = I - V T V^T for normalized reflectors (tau=2).
            # The left replay is the transposed product, hence T^T below.
            gram = tl.dot(
                tl.trans(vectors), vectors, input_precision="ieee"
            )
            row = rank[:, None]
            col = rank[None, :]
            triangular = tl.where(
                (row == col) & active[:, None], 2.0, 0.0
            ).to(tl.float32)
            for current_column in tl.static_range(1, window):
                gram_column = tl.sum(
                    tl.where(col == current_column, gram, 0.0), axis=1
                )
                overlap = tl.sum(
                    tl.where(
                        col < current_column,
                        triangular * gram_column[None, :],
                        0.0,
                    ),
                    axis=1,
                )
                replacement = -2.0 * overlap
                triangular = tl.where(
                    (col == current_column) & (row < current_column),
                    replacement[:, None],
                    triangular,
                )

            rows = union_start + local_row
            row_mask = (rows >= 0) & (rows < n)
            tile = tl.load(
                q + q_base + rows[:, None] * n + columns[None, :],
                mask=row_mask[:, None] & column_mask[None, :],
                other=0.0,
            )
            if use_tf32x3:
                projection = tl.dot(
                    tl.trans(vectors), tile, input_precision="tf32x3"
                )
                transformed = tl.dot(
                    tl.trans(triangular),
                    projection,
                    input_precision="tf32x3",
                )
                tile -= tl.dot(
                    vectors, transformed, input_precision="tf32x3"
                )
            else:
                projection = tl.dot(
                    tl.trans(vectors), tile, input_precision="ieee"
                )
                transformed = tl.dot(
                    tl.trans(triangular),
                    projection,
                    input_precision="ieee",
                )
                tile -= tl.dot(
                    vectors, transformed, input_precision="ieee"
                )
            tl.store(
                q + q_base + rows[:, None] * n + columns[None, :],
                tile,
                mask=row_mask[:, None] & column_mask[None, :],
            )


@torch.no_grad()
def band32_backtransform_compact_wy_from_reflectors(
    vectors: torch.Tensor,
    reflectors: torch.Tensor,
    *,
    use_tf32x3: bool = True,
):
    output = vectors.clone()
    _band32_backtransform_compact_wy_kernel[
        (vectors.shape[0], triton.cdiv(N, 32))
    ](
        output,
        reflectors,
        n=N,
        bandwidth=32,
        max_blocks=MAX_BLOCKS,
        window=32,
        block_rows=64,
        block_cols=32,
        window_count=(N - 2 + 31) // 32,
        use_tf32x3=use_tf32x3,
        num_warps=4,
        num_stages=1,
    )
    return output


def _band32_back_halfwarp_source(cols: int) -> tuple[str, str]:
    threads = cols * 16
    ctas = N // cols
    name = f"research_band32_back_n1024_halfwarp_c{cols}"
    source = rf'''
#include <cuda_runtime.h>
constexpr int N = 1024;
constexpr int B = 32;
constexpr int MAX_BLOCKS = 32;
constexpr int COLS = {cols};
constexpr int PITCH = 1025;
constexpr int CTAS = {ctas};

extern "C" __global__
__launch_bounds__({threads}, 1)
void {name}(
    const float* __restrict__ input,
    float* __restrict__ output,
    const float* __restrict__ reflectors) {{
    const int matrix = blockIdx.x / CTAS;
    const int tile_id = blockIdx.x - matrix * CTAS;
    const int tid = threadIdx.x;
    const int lane16 = tid & 15;
    const int group = tid >> 4;
    const int source_lane = tid & 16;
    const long long qb = (long long)matrix * N * N;
    const long long rb = (long long)matrix * N * MAX_BLOCKS * 64;
    extern __shared__ float tile[];

    for (int index = tid; index < N * COLS; index += blockDim.x) {{
        const int row = index / COLS;
        const int local_col = index - row * COLS;
        tile[local_col * PITCH + row] = input[qb + (long long)row * N
            + tile_id * COLS + local_col];
    }}
    __syncthreads();

    for (int column = N - 3; column >= 0; --column) {{
        const int remaining = N - column - 2;
        const int count = (remaining + B - 1) / B;
        const int first = column + 1;
        for (int block = 0; block < count; ++block) {{
            const int support = first + block * B;
            const int length = min(B, N - support);
            const long long reflector = rb
                + ((long long)column * MAX_BLOCKS + block) * 64;
            const float v0 = lane16 < length
                ? reflectors[reflector + lane16] : 0.0f;
            const float v1 = lane16 + 16 < length
                ? reflectors[reflector + lane16 + 16] : 0.0f;
            float value0 = lane16 < length
                ? tile[group * PITCH + support + lane16] : 0.0f;
            float value1 = lane16 + 16 < length
                ? tile[group * PITCH + support + lane16 + 16] : 0.0f;
            float dot = value0 * v0 + value1 * v1;
            dot += __shfl_down_sync(0xffffffffu, dot, 8, 16);
            dot += __shfl_down_sync(0xffffffffu, dot, 4, 16);
            dot += __shfl_down_sync(0xffffffffu, dot, 2, 16);
            dot += __shfl_down_sync(0xffffffffu, dot, 1, 16);
            dot = __shfl_sync(0xffffffffu, dot, source_lane);
            if (lane16 < length)
                tile[group * PITCH + support + lane16]
                    = value0 - 2.0f * v0 * dot;
            if (lane16 + 16 < length)
                tile[group * PITCH + support + lane16 + 16]
                    = value1 - 2.0f * v1 * dot;
        }}
    }}
    __syncthreads();
    for (int index = tid; index < N * COLS; index += blockDim.x) {{
        const int row = index / COLS;
        const int local_col = index - row * COLS;
        output[qb + (long long)row * N + tile_id * COLS + local_col]
            = tile[local_col * PITCH + row];
    }}
}}
'''
    return source, name


@lru_cache(maxsize=None)
def _band32_back_halfwarp_kernel(cols: int):
    source, name = _band32_back_halfwarp_source(cols)
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source, name), name)


@torch.no_grad()
def band32_backtransform_halfwarp(
    vectors: torch.Tensor, reflectors: torch.Tensor, *, cols: int = 8
):
    output = torch.empty_like(vectors)
    _band32_back_halfwarp_kernel(cols).launch(
        (vectors.shape[0] * (N // cols), 1, 1),
        (cols * 16, 1, 1),
        (vectors, output, reflectors),
        shared_mem=cols * 1025 * 4,
    )
    return output
    return (
        source
        .replace("constexpr int COLS = 2;", "constexpr int COLS = 4;")
        .replace("constexpr int CTAS = 512;", "constexpr int CTAS = 256;")
        .replace(
            "for (int wave = 0; wave < 1; ++wave)",
            "for (int wave = 0; wave < 2; ++wave)",
        )
        .replace(
            "const int local_col = group;",
            "const int local_col = wave * 2 + group;",
        )
    )


@lru_cache(maxsize=1)
def _band32_back_kernel():
    source = _band32_back_source()
    return sub.CUDAKernel(
        sub._fast_nvrtc_compile(source, _B32_BACK_NAME),
        _B32_BACK_NAME,
    )


@torch.no_grad()
def band32_backtransform(vectors: torch.Tensor, reflectors: torch.Tensor):
    output = torch.empty_like(vectors)
    _band32_back_kernel().launch(
        (vectors.shape[0] * 256, 1, 1),
        (64, 1, 1),
        (vectors, output, reflectors),
        shared_mem=_B32_BACK_SHARED_BYTES,
    )
    return output


@torch.no_grad()
def exact1024(data: torch.Tensor):
    band, panels = sub.dense_to_band32(
        data, precision="tf32x3", save_panels=True
    )
    tridiagonal, reflectors = band32_to_tridiagonal(band)
    vectors, values = tridiag_twisted(tridiagonal)
    vectors = band32_backtransform(vectors, reflectors)
    vectors = sub.dense_panel_backtransform_fused(vectors, panels)
    return vectors, values
