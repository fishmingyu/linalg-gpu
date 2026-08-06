"""Temporary GPU3 experiments for homogeneous clustered512.

No submission path imports this file.
"""

from __future__ import annotations

import argparse

import torch
import triton
import triton.language as tl

import submission as s
from reference import check_implementation, generate_input
from utils import clear_l2_cache


_PIVOTED_CHOL_NAME = "gpu3_clustered_projector_pivoted_chol170"
_PIVOTED_CHOL_SOURCE = r'''
extern "C" __global__ __launch_bounds__(512, 1)
void gpu3_clustered_projector_pivoted_chol170(
    const float* __restrict__ matrix,
    float* __restrict__ output,
    int batch) {
  constexpr int N = 512;
  constexpr int R = 170;
  const int b = (int)blockIdx.x;
  const int tid = (int)threadIdx.x;
  if (b >= batch) return;
  matrix += (long long)b * N * N;
  output += (long long)b * N * R;

  __shared__ float reduction_value[N];
  __shared__ int reduction_index[N];
  __shared__ float pivot_row[R];
  float residual = 0.5f * (1.0f - matrix[tid * N + tid]);

  #pragma unroll 1
  for (int column = 0; column < R; ++column) {
    reduction_value[tid] = residual;
    reduction_index[tid] = tid;
    __syncthreads();
    for (int offset = 256; offset > 0; offset >>= 1) {
      if (tid < offset) {
        const float other = reduction_value[tid + offset];
        const int other_index = reduction_index[tid + offset];
        if (other > reduction_value[tid]) {
          reduction_value[tid] = other;
          reduction_index[tid] = other_index;
        }
      }
      __syncthreads();
    }
    const int pivot = reduction_index[0];
    const float inverse_pivot = rsqrtf(fmaxf(reduction_value[0], 1.0e-20f));
    for (int j = tid; j < column; j += N)
      pivot_row[j] = output[pivot * R + j];
    __syncthreads();

    // A is symmetric: reading A[pivot,row] makes the 512 input loads
    // contiguous while producing P_minus[row,pivot].
    float value = 0.5f * ((tid == pivot ? 1.0f : 0.0f)
                          - matrix[pivot * N + tid]);
    #pragma unroll 1
    for (int j = 0; j < column; ++j)
      value = fmaf(-output[tid * R + j], pivot_row[j], value);
    value *= inverse_pivot;
    output[tid * R + column] = value;
    residual = fmaxf(residual - value * value, 0.0f);
    if (tid == pivot) residual = -1.0f;
    __syncthreads();
  }
}
'''


def _pivoted_chol_kernel():
    return s.CUDAKernel(
        s._fast_nvrtc_compile(_PIVOTED_CHOL_SOURCE, _PIVOTED_CHOL_NAME),
        _PIVOTED_CHOL_NAME,
    )


@torch.no_grad()
def pivoted_projector_low(matrix):
    output = torch.empty(
        (matrix.shape[0], 512, 170), device=matrix.device, dtype=torch.float32
    )
    _pivoted_chol_kernel().launch(
        (matrix.shape[0], 1, 1), (512, 1, 1),
        (matrix, output, matrix.shape[0]),
    )
    return output


@torch.no_grad()
def solve_tangent_mixed(matrix):
    previous = torch.get_float32_matmul_precision()
    batch, n, _ = matrix.shape
    rank = 170
    torch.set_float32_matmul_precision("high")
    low = s.clustered_low_projector_512(matrix, rank=rank)
    low = s.cholesky_orthonormalize(
        low, passes=1, ridge=1.0e-6, inverse_precision="high"
    )
    # These two projector products and compact QR are the numerically
    # sensitive pieces.  The tangent-space GEMMs below tolerate TF32.
    torch.set_float32_matmul_precision("highest")
    low = torch.baddbmm(low, matrix, low, beta=0.5, alpha=-0.5)
    vectors = s._clustered_qr_active176(s.clustered_pack_qr_seed176(low))
    raw_low = vectors[:, :, :rank]
    high = vectors[:, :, rank:]
    projected_low = torch.baddbmm(
        raw_low, matrix, raw_low, beta=0.5, alpha=-0.5
    )
    delta = projected_low - raw_low
    torch.set_float32_matmul_precision("high")
    cross = high.mT @ delta
    corrected_low = torch.baddbmm(
        raw_low, high, cross, beta=1.0, alpha=1.0
    )
    corrected_high = torch.baddbmm(
        high, raw_low, cross.mT, beta=1.0, alpha=-1.0
    )
    vectors = torch.cat((corrected_low, corrected_high), dim=-1)
    values = torch.cat((
        -torch.ones((batch, rank), device=matrix.device),
        torch.ones((batch, n-rank), device=matrix.device),
    ), dim=1)
    torch.set_float32_matmul_precision(previous)
    return vectors, values


@triton.jit
def _compact_panel_replay_tf32x3(
    q, panel, triangular,
    q_batch_stride: tl.constexpr,
    panel_batch_stride: tl.constexpr,
    panel_row_stride: tl.constexpr,
    panel_col_stride: tl.constexpr,
    triangular_batch_stride: tl.constexpr,
    triangular_row_stride: tl.constexpr,
    triangular_col_stride: tl.constexpr,
    active_start: tl.constexpr,
    active_rows: tl.constexpr,
    width: tl.constexpr,
    BLOCK_COLS: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
):
    batch = tl.program_id(0)
    col_tile = tl.program_id(1)
    rank = tl.arange(0, 128)
    cols_local = col_tile * BLOCK_COLS + tl.arange(0, BLOCK_COLS)
    cols = active_start + cols_local
    col_mask = cols_local < active_rows

    projection = tl.zeros((128, BLOCK_COLS), tl.float32)
    for row_base in tl.range(0, active_rows, BLOCK_ROWS, num_stages=2):
        rows_local = row_base + tl.arange(0, BLOCK_ROWS)
        rows = active_start + rows_local
        row_mask = rows_local < active_rows
        v = tl.load(
            panel + batch * panel_batch_stride
            + rows_local[:, None] * panel_row_stride
            + rank[None, :] * panel_col_stride,
            mask=row_mask[:, None] & (rank[None, :] < width), other=0.0,
        )
        q_tile = tl.load(
            q + batch * q_batch_stride + rows[:, None] * 512 + cols[None, :],
            mask=row_mask[:, None] & col_mask[None, :], other=0.0,
        )
        projection += tl.dot(tl.trans(v), q_tile, input_precision="tf32x3")

    t = tl.load(
        triangular + batch * triangular_batch_stride
        + rank[:, None] * triangular_row_stride
        + rank[None, :] * triangular_col_stride,
        mask=(rank[:, None] < width) & (rank[None, :] < width), other=0.0,
    )
    transformed = tl.dot(tl.trans(t), projection, input_precision="tf32x3")

    for row_base in tl.range(0, active_rows, BLOCK_ROWS, num_stages=2):
        rows_local = row_base + tl.arange(0, BLOCK_ROWS)
        rows = active_start + rows_local
        row_mask = rows_local < active_rows
        v = tl.load(
            panel + batch * panel_batch_stride
            + rows_local[:, None] * panel_row_stride
            + rank[None, :] * panel_col_stride,
            mask=row_mask[:, None] & (rank[None, :] < width), other=0.0,
        )
        q_ptr = q + batch * q_batch_stride + rows[:, None] * 512 + cols[None, :]
        q_tile = tl.load(
            q_ptr, mask=row_mask[:, None] & col_mask[None, :], other=0.0
        )
        update = tl.dot(v, transformed, input_precision="tf32x3")
        tl.store(
            q_ptr, q_tile - update,
            mask=row_mask[:, None] & col_mask[None, :],
        )


@torch.no_grad()
def compact_qr_split_precision(seed, projection_precision, apply_precision, fused_tf32x3=False):
    """Research copy separating compact-QR replay projection/application."""
    batch, n, active_cols = seed.shape
    h = torch.empty_like(seed)
    tau = torch.zeros((batch, 192), device=seed.device)
    panels = s._clustered_compact_qr_kernels()
    _, t96 = s._n352_gau_t_kernels()
    source = seed
    offset = 0
    nodes = []
    for panel_index, width in enumerate((96, 80)):
        rows = n - offset
        v32 = h.new_empty(batch, width, rows).transpose(1, 2)
        v16 = h.new_empty(batch, width, rows, dtype=torch.float16).transpose(1, 2)
        panels[panel_index].launch(
            (batch, 1, 1), ((width // 8) * 32, 1, 1),
            (source[:, offset:, offset:offset+width],
             h[:, offset:, offset:offset+width],
             tau[:, offset:offset+width], v32, v16),
            shared_mem=(rows * width + width) * 4 + width * 8,
        )
        raw_gram = torch.bmm(v16.mT, v16, out_dtype=torch.float32)
        if width == 96:
            gram = raw_gram
        else:
            gram = torch.zeros((batch, 96, 96), device=seed.device)
            gram[:, :width, :width] = raw_gram
        triangular = torch.empty_like(gram)
        t96.launch(
            (batch, 1, 1), (512, 1, 1),
            (gram, tau[:, offset:offset+96], triangular, int(tau.stride(0))),
            shared_mem=36864,
        )
        middle = gram[:, 64:, :64] @ triangular[:, :64, :64]
        torch.baddbmm(
            triangular[:, 64:, :64], triangular[:, 64:, 64:], middle,
            beta=0.0, alpha=-1.0, out=triangular[:, 64:, :64],
        )
        triangular = triangular[:, :width, :width]
        nodes.append((offset, v32, triangular))
        if offset + width < active_cols:
            trailing_input = source[:, offset:, offset+width:active_cols]
            trailing_output = h[:, offset:, offset+width:active_cols]
            transformed = triangular @ (v32.mT @ trailing_input)
            torch.baddbmm(
                trailing_input, v16, transformed.half(), beta=1.0, alpha=-1.0,
                out=trailing_output, out_dtype=torch.float32,
            )
        source = h
        offset += width

    q = s._e162_batched_identity512(batch, seed.device)
    for offset, panel, triangular in reversed(nodes):
        if fused_tf32x3:
            active_rows = n - offset
            _compact_panel_replay_tf32x3[(batch, triton.cdiv(active_rows, 16))](
                q, panel, triangular,
                q_batch_stride=q.stride(0),
                panel_batch_stride=panel.stride(0),
                panel_row_stride=panel.stride(1),
                panel_col_stride=panel.stride(2),
                triangular_batch_stride=triangular.stride(0),
                triangular_row_stride=triangular.stride(1),
                triangular_col_stride=triangular.stride(2),
                active_start=offset, active_rows=active_rows, width=panel.shape[-1],
                BLOCK_COLS=16, BLOCK_ROWS=32,
                num_warps=8, num_stages=2,
            )
            continue
        torch.set_float32_matmul_precision(projection_precision)
        if offset:
            active = q[:, offset:, offset:]
            transformed = triangular.mT @ panel.mT
        else:
            active = q
            transformed = triangular.mT @ (panel.mT @ active)
        torch.set_float32_matmul_precision(apply_precision)
        torch.baddbmm(
            active, panel, transformed, beta=1.0, alpha=-1.0, out=active
        )
    return q


@torch.no_grad()
def solve_raw_split_qr(matrix, projection_precision, apply_precision):
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("high")
    batch = matrix.shape[0]
    low = s.clustered_low_projector_512(matrix, rank=170)
    low = s.cholesky_orthonormalize(
        low, passes=1, ridge=1.0e-6, inverse_precision="high"
    )
    # Accurate purification isolates QR replay precision from range error.
    torch.set_float32_matmul_precision("highest")
    low = torch.baddbmm(low, matrix, low, beta=0.5, alpha=-0.5)
    q = compact_qr_split_precision(
        s.clustered_pack_qr_seed176(low), projection_precision, apply_precision
    )
    values = torch.cat((
        -torch.ones((batch, 170), device=matrix.device),
        torch.ones((batch, 342), device=matrix.device),
    ), dim=1)
    torch.set_float32_matmul_precision(previous)
    return q, values


@torch.no_grad()
def solve_raw_tf32x3_qr(matrix):
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("high")
    batch = matrix.shape[0]
    low = s.clustered_low_projector_512(matrix, rank=170)
    low = s.cholesky_orthonormalize(
        low, passes=1, ridge=1.0e-6, inverse_precision="high"
    )
    torch.set_float32_matmul_precision("highest")
    low = torch.baddbmm(low, matrix, low, beta=0.5, alpha=-0.5)
    q = compact_qr_split_precision(
        s.clustered_pack_qr_seed176(low), "high", "high", fused_tf32x3=True
    )
    values = torch.cat((
        -torch.ones((batch, 170), device=matrix.device),
        torch.ones((batch, 342), device=matrix.device),
    ), dim=1)
    torch.set_float32_matmul_precision(previous)
    return q, values


@torch.no_grad()
def solve(matrix: torch.Tensor, *, owned_cqr: bool, correction: str, pivoted: bool = False, pivot_purify: bool = False):
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("high")
    batch, n, _ = matrix.shape
    rank = 170

    low = pivoted_projector_low(matrix) if pivoted else s.clustered_low_projector_512(matrix, rank=rank)
    if pivoted:
        if pivot_purify:
            low = torch.baddbmm(low, matrix, low, beta=0.5, alpha=-0.5)
    elif owned_cqr:
        packed = s.clustered_pack_qr_seed176(low)
        packed = s._cholesky_orthonormalize_cuda176(
            packed, passes=1, ridge=1.0e-6, inverse_precision="high"
        )
        low = packed[:, :, :rank]
    else:
        low = s.cholesky_orthonormalize(
            low, passes=1, ridge=1.0e-6, inverse_precision="high"
        )
    if not pivoted:
        low = torch.baddbmm(low, matrix, low, beta=0.5, alpha=-0.5)

    seed = s.clustered_pack_qr_seed176(low)
    vectors = s._clustered_qr_active176(seed)
    raw_low = vectors[:, :, :rank]
    low = torch.baddbmm(raw_low, matrix, raw_low, beta=0.5, alpha=-0.5)

    if correction == "full":
        eye = torch.eye(n, device=matrix.device).expand(batch, -1, -1)
        vectors[:, :, :rank] = low
        vectors = 0.5 * vectors @ (3.0 * eye - vectors.mT @ vectors)
    elif correction.startswith("tangent"):
        high = vectors[:, :, rank:]
        delta = low - raw_low
        tangent_precision = correction.split("_", 1)[1]
        torch.set_float32_matmul_precision(tangent_precision)
        cross = high.mT @ delta
        corrected_low = torch.baddbmm(
            raw_low, high, cross, beta=1.0, alpha=1.0
        )
        corrected_high = torch.baddbmm(
            high, raw_low, cross.mT, beta=1.0, alpha=-1.0
        )
        vectors = torch.cat((corrected_low, corrected_high), dim=-1)
    else:
        high = vectors[:, :, rank:]
        torch.set_float32_matmul_precision(correction)
        low_gram = low.mT @ low
        low = torch.baddbmm(low, low, low_gram, beta=1.5, alpha=-0.5)
        cross = low.mT @ high
        high = torch.baddbmm(high, low, cross, beta=1.0, alpha=-1.0)
        vectors = torch.cat((low, high), dim=-1)

    values = torch.cat((
        -torch.ones((batch, rank), device=matrix.device),
        torch.ones((batch, n-rank), device=matrix.device),
    ), dim=1)
    torch.set_float32_matmul_precision(previous)
    return vectors, values


def metrics(matrix, output):
    q, values = output
    q64, a64, l64 = q.double(), matrix.double(), values.double()
    epsn = torch.finfo(torch.float32).eps * 512
    orth = torch.linalg.matrix_norm(
        q64.mT @ q64 - torch.eye(512, device=q.device, dtype=torch.double),
        ord=1, dim=(-2, -1),
    ) / epsn
    eigen = torch.linalg.matrix_norm(
        a64 @ q64 - q64 * l64[:, None, :], ord=1, dim=(-2, -1)
    ) / (epsn * torch.linalg.matrix_norm(a64, ord=1, dim=(-2, -1)))
    return float(eigen.max()), float(orth.max())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--variant",
        choices=("baseline", "block_high", "block_highest", "tangent_high", "tangent_highest", "tangent_mixed", "qr_hh", "qr_lh", "qr_hl", "qr_ll", "qr_tf32x3", "owned_full", "owned_block_high", "owned_block_highest", "owned_tangent_high", "owned_tangent_highest", "pivot_full", "pivot_purify_full", "pivot_raw", "pivot_purify_raw"),
        required=True,
    )
    parser.add_argument("--seed", type=int, action="append", required=True)
    parser.add_argument("--timing-seed", type=int)
    args = parser.parse_args()
    owned = args.variant.startswith("owned")
    pivoted = args.variant.startswith("pivot")
    pivot_purify = args.variant.startswith("pivot_purify")
    if args.variant in ("baseline", "owned_full", "pivot_full", "pivot_purify_full"):
        correction = "full"
    elif args.variant in ("pivot_raw", "pivot_purify_raw"):
        correction = "raw"
    elif "tangent" in args.variant:
        correction = "tangent_highest" if args.variant.endswith("highest") else "tangent_high"
    else:
        correction = "highest" if args.variant.endswith("highest") else "high"

    def run(x):
        if args.variant == "qr_tf32x3":
            return solve_raw_tf32x3_qr(x)
        if args.variant.startswith("qr_"):
            code = args.variant[3:]
            projection = "highest" if code[0] == "h" else "high"
            apply = "highest" if code[1] == "h" else "high"
            return solve_raw_split_qr(x, projection, apply)
        if args.variant == "tangent_mixed":
            return solve_tangent_mixed(x)
        if correction == "raw":
            previous = torch.get_float32_matmul_precision()
            torch.set_float32_matmul_precision("high")
            low = pivoted_projector_low(x)
            if pivot_purify:
                low = torch.baddbmm(low, x, low, beta=0.5, alpha=-0.5)
            q = s._clustered_qr_active176(s.clustered_pack_qr_seed176(low))
            values = torch.cat((
                -torch.ones((x.shape[0], 170), device=x.device),
                torch.ones((x.shape[0], 342), device=x.device),
            ), dim=1)
            torch.set_float32_matmul_precision(previous)
            return q, values
        return solve(
            x, owned_cqr=owned, correction=correction,
            pivoted=pivoted, pivot_purify=pivot_purify,
        )

    warm = generate_input(640, 512, 0, args.seed[0], "clustered")
    run(warm)
    torch.cuda.synchronize()
    del warm
    for seed in args.seed:
        x = generate_input(640, 512, 0, seed, "clustered")
        output = run(x)
        good, message = check_implementation(x, output)
        eig, orth = metrics(x, output)
        print("CHECK", args.variant, seed, good, f"eig={eig:.3f}", f"orth={orth:.3f}", message, flush=True)
        del x, output

    if args.timing_seed is not None:
        x = generate_input(640, 512, 0, args.timing_seed, "clustered")
        for _ in range(3):
            run(x)
        durations = []
        for _ in range(12):
            torch.cuda.synchronize()
            clear_l2_cache()
            begin = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            begin.record()
            output = run(x)
            end.record()
            torch.cuda.synchronize()
            durations.append(begin.elapsed_time(end))
            del output
        ordered = sorted(durations)
        print("TIMING", args.variant, durations, "median", ordered[len(ordered)//2], "best", ordered[0])


if __name__ == "__main__":
    main()
