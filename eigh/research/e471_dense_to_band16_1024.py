"""Prototype a true rank-16 dense-to-band stage for exact n1024.

The production two-stage route uses rank/bandwidth 32.  Its second-stage
bulge chase costs about 28 ms for mixed1024's exact subgroup.  This prototype
halves the first-stage panel width and measures the complete first-stage plus
the existing cluster8 B16 chase before investing in replay/repair integration.
"""

from __future__ import annotations

import functools
import statistics

import torch
import triton
import triton.language as tl

import submission as sub
from reference import generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.e436_band1024_cluster_thread_sweep import reduce as b32_chase
from research.prototype_exact1024 import band16_to_tridiagonal
from utils import clear_l2_cache


RANK = 16
N = 1024


@functools.cache
def panel_kernels():
    names = []
    wrappers = []
    for active_start in range(RANK, N, RANK):
        rows = N - active_start
        name = f"e471_qr_n1024_r{rows}_b16"
        names.append(name)
        wrappers.append(
            f'''\nextern "C" __global__ __cluster_dims__(2, 1, 1)
__launch_bounds__(64, 1)
void {name}(const float* input, float* output, float* tau,
            float* v_fp32, __half* v_fp16) {{
  qr2_gau_panel_body<{rows}, 16, 1024, 4>(
      input, output, tau, v_fp32, v_fp16);
}}
'''
        )
    source = sub._N1024_GAU_PANEL_SOURCE + "".join(wrappers)
    image = sub._fast_nvrtc_compile(source, names[0])
    return tuple(sub.CUDAKernel(image, name) for name in names)


T16_NAME = "e471_fused_gram_t16"
T16_SOURCE = r'''
#include <cuda_runtime.h>

extern "C" __global__ __launch_bounds__(256, 1)
void e471_fused_gram_t16(
    const float* __restrict__ panel,
    const float* __restrict__ tau,
    float* __restrict__ output,
    int panel_rows,
    long long tau_stride) {
  constexpr int K = 16;
  const int tid = threadIdx.x;
  const int batch = blockIdx.x;
  const long long panel_base = (long long)batch * panel_rows * K;
  const float* tau_b = tau + (long long)batch * tau_stride;
  float* output_b = output + (long long)batch * K * K;
  __shared__ float lower[K * K];
  __shared__ float inverse[K * K];

  if (tid < K * K) {
    const int row = tid / K;
    const int col = tid - row * K;
    float value = 0.0f;
    if (col < row) {
      for (int k = 0; k < panel_rows; ++k)
        value = fmaf(
            panel[panel_base + k + (long long)row * panel_rows],
            panel[panel_base + k + (long long)col * panel_rows],
            value);
    }
    lower[tid] = value;
    inverse[tid] = 0.0f;
  }
  __syncthreads();

  if (tid < K) {
    const int column = tid;
    #pragma unroll
    for (int row = 0; row < K; ++row) {
      float value = row == column ? 1.0f : 0.0f;
      #pragma unroll
      for (int k = 0; k < row; ++k)
        value = fmaf(-lower[row * K + k],
                     inverse[k * K + column], value);
      inverse[row * K + column] = value * tau_b[row];
    }
  }
  __syncthreads();
  if (tid < K * K) {
    const int row = tid / K;
    const int col = tid - row * K;
    output_b[tid] = col <= row ? inverse[tid] : 0.0f;
  }
}
'''


@functools.cache
def t16_kernel():
    return sub.CUDAKernel(
        sub._fast_nvrtc_compile(T16_SOURCE, T16_NAME), T16_NAME
    )


@triton.jit
def matrix_panel16(
    matrix, panel, output, n: tl.constexpr, active_start, panel_rows,
    block_m: tl.constexpr, block_k: tl.constexpr,
    use_tf32x3: tl.constexpr,
):
    batch = tl.program_id(0)
    tile_m = tl.program_id(1)
    rows = tile_m * block_m + tl.arange(0, block_m)
    columns = tl.arange(0, 16)
    accumulator = tl.zeros((block_m, 16), tl.float32)
    for current_k in tl.range(active_start, n, block_k):
        inner = current_k + tl.arange(0, block_k)
        left = tl.load(
            matrix + batch * n * n + rows[:, None] * n + inner[None, :],
            mask=(rows[:, None] < n) & (inner[None, :] < n), other=0.0,
        )
        local = inner - active_start
        right = tl.load(
            panel + batch * panel_rows * 16
            + local[:, None] + columns[None, :] * panel_rows,
            mask=(local[:, None] >= 0) & (local[:, None] < panel_rows),
            other=0.0,
        )
        if use_tf32x3:
            accumulator += tl.dot(left, right, input_precision="tf32x3")
        else:
            accumulator += tl.dot(left, right, input_precision="tf32")
    tl.store(
        output + batch * n * 16 + rows[:, None] * 16 + columns[None, :],
        accumulator, mask=rows[:, None] < n,
    )


@triton.jit
def companion16(
    product, panel, triangular, output, n: tl.constexpr,
    active_start, panel_rows, block_m: tl.constexpr,
    block_k: tl.constexpr,
):
    batch = tl.program_id(0)
    tile_m = tl.program_id(1)
    rows = tile_m * block_m + tl.arange(0, block_m)
    rank = tl.arange(0, 16)
    control = tl.zeros((16, 16), tl.float32)
    for current_k in tl.range(0, panel_rows, block_k):
        inner = current_k + tl.arange(0, block_k)
        left = tl.load(
            panel + batch * panel_rows * 16
            + inner[None, :] + rank[:, None] * panel_rows,
            mask=inner[None, :] < panel_rows, other=0.0,
        )
        right = tl.load(
            product + batch * n * 16
            + (active_start + inner[:, None]) * 16 + rank[None, :],
            mask=inner[:, None] < panel_rows, other=0.0,
        )
        control += tl.dot(left, right, input_precision="ieee")
    triangular_block = tl.load(
        triangular + batch * 16 * 16
        + rank[:, None] * 16 + rank[None, :]
    )
    correction = tl.dot(triangular_block, control, input_precision="ieee")
    correction = tl.dot(
        correction, tl.trans(triangular_block), input_precision="ieee"
    )
    product_rows = tl.load(
        product + batch * n * 16 + rows[:, None] * 16 + rank[None, :],
        mask=rows[:, None] < n, other=0.0,
    )
    y = tl.dot(product_rows, tl.trans(triangular_block), input_precision="ieee")
    local_rows = rows - active_start
    panel_rows_block = tl.load(
        panel + batch * panel_rows * 16
        + local_rows[:, None] + rank[None, :] * panel_rows,
        mask=(local_rows[:, None] >= 0) & (local_rows[:, None] < panel_rows),
        other=0.0,
    )
    companion = y - 0.5 * tl.dot(
        panel_rows_block, correction, input_precision="ieee"
    )
    tl.store(
        output + batch * n * 16 + rows[:, None] * 16 + rank[None, :],
        companion, mask=rows[:, None] < n,
    )


@triton.jit
def symmetric_update16(
    matrix, panel, companion, output, n: tl.constexpr,
    active_start, panel_rows, block: tl.constexpr,
    use_tf32x3: tl.constexpr,
):
    batch = tl.program_id(0)
    tile_m = tl.program_id(1)
    tile_n = tl.program_id(2)
    rows = tile_m * block + tl.arange(0, block)
    columns = tile_n * block + tl.arange(0, block)
    rank = tl.arange(0, 16)
    row_mask = rows < n
    column_mask = columns < n
    matrix_block = tl.load(
        matrix + batch * n * n + rows[:, None] * n + columns[None, :],
        mask=row_mask[:, None] & column_mask[None, :], other=0.0,
    )
    local_rows = rows - active_start
    local_columns = columns - active_start
    vr = tl.load(
        panel + batch * panel_rows * 16
        + local_rows[:, None] + rank[None, :] * panel_rows,
        mask=(local_rows[:, None] >= 0) & (local_rows[:, None] < panel_rows),
        other=0.0,
    )
    vc = tl.load(
        panel + batch * panel_rows * 16
        + local_columns[:, None] + rank[None, :] * panel_rows,
        mask=(local_columns[:, None] >= 0) & (local_columns[:, None] < panel_rows),
        other=0.0,
    )
    wr = tl.load(
        companion + batch * n * 16
        + rows[:, None] * 16 + rank[None, :],
        mask=row_mask[:, None], other=0.0,
    )
    wc = tl.load(
        companion + batch * n * 16
        + columns[:, None] * 16 + rank[None, :],
        mask=column_mask[:, None], other=0.0,
    )
    if use_tf32x3:
        update = tl.dot(vr, tl.trans(wc), input_precision="tf32x3")
        update += tl.dot(wr, tl.trans(vc), input_precision="tf32x3")
    else:
        update = tl.dot(vr, tl.trans(wc), input_precision="tf32")
        update += tl.dot(wr, tl.trans(vc), input_precision="tf32")
    tl.store(
        output + batch * n * n + rows[:, None] * n + columns[None, :],
        matrix_block - update,
        mask=row_mask[:, None] & column_mask[None, :],
    )


def block_update16(matrix, panel, triangular, active_start, precision):
    batch, n, _ = matrix.shape
    panel_rows = n - active_start
    tiles = triton.cdiv(n, 64)
    product = torch.empty((batch, n, 16), device=matrix.device)
    matrix_panel16[(batch, tiles)](
        matrix, panel, product, n, active_start, panel_rows,
        block_m=64, block_k=64, use_tf32x3=precision == "tf32x3",
        num_warps=8, num_stages=3,
    )
    companion = torch.empty_like(product)
    companion16[(batch, tiles)](
        product, panel, triangular, companion, n, active_start, panel_rows,
        block_m=64, block_k=64, num_warps=8, num_stages=2,
    )
    output = torch.empty_like(matrix)
    symmetric_update16[(batch, tiles, tiles)](
        matrix, panel, companion, output, n, active_start, panel_rows,
        block=64, use_tf32x3=precision == "tf32x3",
        num_warps=8, num_stages=2,
    )
    return output


@torch.no_grad()
def dense_to_band16(matrix, precision="tf32x3", save_panels=False):
    batch, n, _ = matrix.shape
    reduced = matrix.clone()
    qr_output = torch.empty_like(matrix)
    tau = torch.empty((batch, n), device=matrix.device)
    panels = []
    kernels = panel_kernels()
    for panel_id, panel_start in enumerate(range(0, n - RANK, RANK)):
        active_start = panel_start + RANK
        rows = n - active_start
        v32 = torch.empty(
            (batch, RANK, rows), device=matrix.device
        ).transpose(1, 2)
        v16 = torch.empty(
            (batch, RANK, rows), device=matrix.device,
            dtype=torch.float16,
        ).transpose(1, 2)
        kernels[panel_id].launch(
            (batch * 2, 1, 1), (64, 1, 1),
            (
                reduced[:, active_start:, panel_start:panel_start + RANK],
                qr_output[:, active_start:, panel_start:panel_start + RANK],
                tau[:, panel_start:panel_start + RANK], v32, v16,
            ),
            shared_mem=(rows * (RANK // 2) + RANK) * 4 + RANK * 8,
        )
        if rows == RANK:
            factored = qr_output[
                :, active_start:, panel_start:panel_start + RANK
            ]
            identity = torch.eye(RANK, device=matrix.device).expand(batch, -1, -1)
            reconstructed = torch.tril(factored, diagonal=-1) + identity
            v32 = reconstructed.mT.contiguous().mT
        triangular = torch.empty(
            (batch, RANK, RANK), device=matrix.device
        )
        t16_kernel().launch(
            (batch, 1, 1), (256, 1, 1),
            (v32, tau[:, panel_start:panel_start + RANK], triangular, rows, n),
        )
        reduced = block_update16(
            reduced, v32, triangular, active_start, precision
        )
        if save_panels:
            panels.append((active_start, v32, triangular))
    return reduced, panels


def timed(function, repeats=7):
    function()
    torch.cuda.synchronize()
    samples = []
    for _ in range(repeats):
        clear_l2_cache()
        begin, end = torch.cuda.Event(True), torch.cuda.Event(True)
        begin.record()
        result = function()
        end.record()
        end.synchronize()
        samples.append(begin.elapsed_time(end))
        del result
    return statistics.median(samples), samples


@torch.no_grad()
def main():
    data = generate_input(
        60, 1024, 2, benchmark_input_seed(770002), "mixed"
    )
    _, repeated, _, stats = sub._e094_fused_n1024_route(data)
    dynamic = stats[:, 3] / stats[:, 2].clamp_min(1.0e-30)
    ratio = stats[:, 0] / stats[:, 1].clamp_min(1.0e-30).sqrt()
    dense = (
        (dynamic > 1.0e3) & (dynamic < 1.0e6) & (ratio.abs() < 0.5)
    )
    matrix = data[~(dense | repeated)].contiguous()
    print(f"exact_batch={matrix.shape[0]}", flush=True)
    b32, _ = sub.dense_to_band32(
        matrix, precision="tf32x3", save_panels=False
    )
    b16, _ = dense_to_band16(matrix, save_panels=False)
    rows = torch.arange(N, device=data.device)[:, None]
    columns = torch.arange(N, device=data.device)[None, :]
    outside16 = b16.masked_select((rows - columns).abs() > 16)
    outside32 = b32.masked_select((rows - columns).abs() > 32)
    print(
        f"outside16={outside16.abs().amax().item():.8g} "
        f"outside32={outside32.abs().amax().item():.8g}", flush=True,
    )
    configurations = (
        ("dense_b32", lambda: sub.dense_to_band32(
            matrix, precision="tf32x3", save_panels=False
        )),
        ("dense_b16", lambda: dense_to_band16(matrix, save_panels=False)),
        ("chase_b32", lambda: b32_chase(b32, 4, 1024)),
        ("chase_b16", lambda: band16_to_tridiagonal(b16)),
    )
    for name, function in configurations:
        median, samples = timed(function)
        print(f"{name} median={median:.6f} samples={samples}", flush=True)


if __name__ == "__main__":
    main()
