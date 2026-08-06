"""P8 compact-operator WMMA consumer prototype for E549's B32 chase.

Research only.  Production range kernels provide dependency-correct reflector
oracles.  This prototype regroups eight consecutive output columns by spatial
block, composes their Householders, and applies each local similarity update
with TF32 or TF32x3 WMMA.  Spatial blocks are consumed in descending order;
that ordering is the exact compact-WY reordering of the original column-major
P/U DAG and preserves the two-block overlap rather than racing adjacent tiles.

The reflector producer is intentionally not replaced.  Therefore full timings
are a component bound, never a promotion candidate.
"""

from __future__ import annotations

import functools
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import submission as sub
from reference import generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.b200_band32_safe_quad import safe_source
from utils import clear_l2_cache


EXPECTED_HASH = "abf45789e98c31ae52e17cdaeb516df02141adfb696eaede58cd35660bf98f4b"
EXPECTED_VISIBLE_GPU = "2"
EXPECTED_GPU_UUID = "98a64eff-8576-c204-4c2a-bd1ded23cc72"
OUTPUT = ROOT / "results/e672_e549_p8_compact_wmma.json"
DECLARED_SEED = 770002
PAIRS = 8


def source_hash():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def watchdog(result, stage):
    observed = source_hash()
    result.setdefault("hash_watchdog", []).append(
        {"stage": stage, "sha256": observed, "matches": observed == EXPECTED_HASH}
    )
    print(f"hash stage={stage} sha={observed} match={observed == EXPECTED_HASH}", flush=True)
    if observed != EXPECTED_HASH:
        raise RuntimeError(f"source drift at {stage}: {observed}")


def environment_audit():
    if os.environ.get("CUDA_VISIBLE_DEVICES") != EXPECTED_VISIBLE_GPU:
        raise RuntimeError("expected CUDA_VISIBLE_DEVICES=2")
    device = torch.cuda.current_device()
    props = torch.cuda.get_device_properties(device)
    if str(props.uuid) != EXPECTED_GPU_UUID:
        raise RuntimeError(f"wrong GPU {props.uuid}")
    current = int(torch.cuda.current_stream(device).cuda_stream)
    default = int(torch.cuda.default_stream(device).cuda_stream)
    if current != default:
        raise RuntimeError("non-default CUDA stream")
    completed = subprocess.run(
        [
            "nvidia-smi",
            "--query-compute-apps=pid,gpu_uuid,used_memory",
            "--format=csv,noheader,nounits",
        ],
        check=True,
        text=True,
        capture_output=True,
    )
    foreign = []
    for line in completed.stdout.splitlines():
        fields = [part.strip() for part in line.split(",")]
        if len(fields) >= 3 and fields[1].removeprefix("GPU-") == str(props.uuid):
            if int(fields[0]) != os.getpid():
                foreign.append(fields)
    if foreign:
        raise RuntimeError(f"foreign GPU2 processes: {foreign}")
    return {
        "name": props.name,
        "uuid": str(props.uuid),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "default_stream_verified": True,
        "foreign_processes": foreign,
    }


def exact_mask(data):
    _, repeated, _, stats = sub._e094_fused_n1024_route(data)
    dynamic = stats[:, 3] / stats[:, 2].clamp_min(1.0e-30)
    ratio = stats[:, 0] / stats[:, 1].clamp_min(1.0e-30).sqrt()
    dense = (dynamic > 1.0e3) & (dynamic < 1.0e6) & (ratio.abs() < 0.5)
    clustered = (dynamic < 1.01) & (ratio > 1.0) & ~repeated
    repeated = repeated & ~(dense | clustered)
    return ~(dense | repeated | clustered)


@torch.no_grad()
def actual_common_band():
    data = generate_input(
        60, 1024, 2, benchmark_input_seed(DECLARED_SEED), "mixed"
    )
    exact = data[exact_mask(data)].contiguous()
    native = sub._e549_native_band32_mask(exact)
    dense = exact[~native].contiguous()
    reduced, _ = sub.dense_to_band32(
        dense,
        precision="tf32",
        save_panels=False,
        symmetric_update=True,
    )
    band = torch.cat((reduced, exact[native].contiguous()), dim=0)
    return band, {
        "exact": int(exact.shape[0]),
        "dense_reduced": int(dense.shape[0]),
        "native_band": int(native.sum().item()),
    }


def range_source(start, end, name):
    source = safe_source(name, quad=True)
    old = "    for (int output_column = 0; output_column < n - 2; ++output_column) {"
    new = f"    for (int output_column = {start}; output_column < {end}; ++output_column) {{"
    if source.count(old) != 1:
        raise RuntimeError("production output-column loop changed")
    return source.replace(old, new, 1)


def chain_only_source(name):
    source = range_source(0, 1022, name)
    begin = source.index("        // Only rank 0 owns the prefix row/column.\n")
    end = source.rindex("        cluster.sync();")
    return source[:begin] + source[end:]


@functools.cache
def range_kernel(start, end):
    name = f"e672_range_{start}_{end}"
    return sub.CUDAKernel(
        sub._fast_nvrtc_compile(range_source(start, end, name), name), name
    )


@functools.cache
def chain_kernel():
    name = "e672_chain_only_full"
    return sub.CUDAKernel(
        sub._fast_nvrtc_compile(chain_only_source(name), name), name
    )


CUDA_TEMPLATE = r'''
#include <cuda_runtime.h>
#include <mma.h>

using namespace nvcuda;

extern "C" __global__ __cluster_dims__(1, 1, 1) __launch_bounds__(256, 1)
void __KERNEL_NAME__(
    float* __restrict__ matrix,
    const float* __restrict__ reflectors,
    int batch_count,
    int panel_columns) {
  constexpr int N = 1024;
  constexpr int B = 32;
  constexpr int P = 8;
  constexpr int R = 48;
  constexpr int C = 128;
  constexpr bool USE_X3 = __USE_X3__;
  const int batch = blockIdx.x;
  if (batch >= batch_count) return;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const long long matrix_base = (long long)batch * N * N;
  const long long reflector_base = (long long)batch * N * 32 * 64;

  __shared__ __align__(16) float op_hi[R * R];
  __shared__ __align__(16) float op_lo[R * R];
  // During the right product these are CxR.  During the left product they
  // are reinterpreted as RxC, which has the same element count.
  __shared__ __align__(16) float operand_hi[C * R];
  __shared__ __align__(16) float operand_lo[C * R];
  __shared__ __align__(16) float temporary[C * R];
  __shared__ __align__(16) float result[R * C];
  __shared__ float v[R];
  __shared__ float projection[R];

  for (int panel_start = 0; panel_start < panel_columns; panel_start += P) {
    const int max_blocks = (N - panel_start - 2 + B - 1) / B;
    // Descending spatial-block order is essential.  It is the exact
    // reordering of the original column-major reflector product; adjacent
    // 39-row unions overlap by seven rows and are never raced.
    for (int spatial = max_blocks - 1; spatial >= 0; --spatial) {
      const int support_start = panel_start + 1 + spatial * B;
      const int support_rows = min(B + P - 1, N - support_start);
      if (support_rows <= 0) continue;
      const int window_start = support_start - B;

      for (int index = tid; index < R * R; index += blockDim.x) {
        const int row = index / R;
        const int col = index - row * R;
        op_hi[index] = row == col ? 1.0f : 0.0f;
      }
      __syncthreads();

      // O = H_c0 H_c1 ... H_c7.  Reflectors within each original column
      // are disjoint; regrouping by descending spatial block retains every
      // cross-column dependency and the two-block lookahead overlap.
      #pragma unroll
      for (int local_column = 0; local_column < P; ++local_column) {
        const int column = panel_start + local_column;
        const int block_count = column < panel_columns
            ? (N - column - 2 + B - 1) / B : 0;
        if (tid < R) {
          const int lane = tid - local_column;
          const int global_row = support_start + tid;
          const bool active = spatial < block_count
              && lane >= 0 && lane < B && global_row < N;
          v[tid] = active
              ? reflectors[reflector_base
                  + ((long long)column * 32 + spatial) * 64 + lane]
              : 0.0f;
        }
        __syncthreads();
        for (int row = tid; row < R; row += blockDim.x) {
          float total = 0.0f;
          #pragma unroll
          for (int item = 0; item < R; ++item)
            total = fmaf(op_hi[row * R + item], v[item], total);
          projection[row] = total;
        }
        __syncthreads();
        for (int index = tid; index < R * R; index += blockDim.x) {
          const int row = index / R;
          const int col = index - row * R;
          op_hi[index] = fmaf(-2.0f * projection[row], v[col], op_hi[index]);
        }
        __syncthreads();
      }

      for (int index = tid; index < R * R; index += blockDim.x) {
        const float high = wmma::__float_to_tf32(op_hi[index]);
        op_lo[index] = USE_X3
            ? wmma::__float_to_tf32(op_hi[index] - high) : 0.0f;
        op_hi[index] = high;
      }
      for (int index = tid; index < C * R; index += blockDim.x) {
        const int local_row = index / R;
        const int local_col = index - local_row * R;
        const int row = window_start + local_row;
        const int col = support_start + local_col;
        const float value = row >= 0 && row < N && col >= 0 && col < N
            ? matrix[matrix_base + (long long)row * N + col] : 0.0f;
        const float high = wmma::__float_to_tf32(value);
        operand_hi[index] = high;
        operand_lo[index] = USE_X3 ? wmma::__float_to_tf32(value - high) : 0.0f;
      }
      __syncthreads();

      // Right update: temporary(C,R) = A(C,R) * O(R,R).
      for (int tile = warp; tile < (C / 16) * (R / 16); tile += 8) {
        const int tile_m = tile / (R / 16);
        const int tile_n = tile - tile_m * (R / 16);
        wmma::fragment<wmma::accumulator, 16, 16, 8, float> acc;
        wmma::fill_fragment(acc, 0.0f);
        #pragma unroll
        for (int block_k = 0; block_k < R; block_k += 8) {
          wmma::fragment<wmma::matrix_a, 16, 16, 8,
                         wmma::precision::tf32, wmma::row_major> ah;
          wmma::fragment<wmma::matrix_b, 16, 16, 8,
                         wmma::precision::tf32, wmma::row_major> bh;
          wmma::load_matrix_sync(
              ah, operand_hi + tile_m * 16 * R + block_k, R);
          wmma::load_matrix_sync(
              bh, op_hi + block_k * R + tile_n * 16, R);
          wmma::mma_sync(acc, ah, bh, acc);
          if constexpr (USE_X3) {
            wmma::fragment<wmma::matrix_a, 16, 16, 8,
                           wmma::precision::tf32, wmma::row_major> al;
            wmma::fragment<wmma::matrix_b, 16, 16, 8,
                           wmma::precision::tf32, wmma::row_major> bl;
            wmma::load_matrix_sync(
                al, operand_lo + tile_m * 16 * R + block_k, R);
            wmma::load_matrix_sync(
                bl, op_lo + block_k * R + tile_n * 16, R);
            wmma::mma_sync(acc, ah, bl, acc);
            wmma::mma_sync(acc, al, bh, acc);
          }
        }
        wmma::store_matrix_sync(
            temporary + tile_m * 16 * R + tile_n * 16,
            acc, R, wmma::mem_row_major);
      }
      __syncthreads();

      // Assemble B(R,C), where B=A*O on columns R and B=A elsewhere.
      for (int index = tid; index < R * C; index += blockDim.x) {
        const int local_row = index / C;
        const int local_col = index - local_row * C;
        const int row = support_start + local_row;
        const int col = window_start + local_col;
        float value = 0.0f;
        if (local_row < support_rows && row >= 0 && row < N
            && col >= 0 && col < N) {
          if (local_col >= B && local_col < B + support_rows)
            value = temporary[(B + local_row) * R + local_col - B];
          else
            value = matrix[matrix_base + (long long)row * N + col];
        }
        const float high = wmma::__float_to_tf32(value);
        operand_hi[index] = high;
        operand_lo[index] = USE_X3 ? wmma::__float_to_tf32(value - high) : 0.0f;
      }
      __syncthreads();

      // Left update: result(R,C) = O.T(R,R) * B(R,C).
      for (int tile = warp; tile < (R / 16) * (C / 16); tile += 8) {
        const int tile_m = tile / (C / 16);
        const int tile_n = tile - tile_m * (C / 16);
        wmma::fragment<wmma::accumulator, 16, 16, 8, float> acc;
        wmma::fill_fragment(acc, 0.0f);
        #pragma unroll
        for (int block_k = 0; block_k < R; block_k += 8) {
          wmma::fragment<wmma::matrix_a, 16, 16, 8,
                         wmma::precision::tf32, wmma::col_major> ah;
          wmma::fragment<wmma::matrix_b, 16, 16, 8,
                         wmma::precision::tf32, wmma::row_major> bh;
          wmma::load_matrix_sync(
              ah, op_hi + block_k * R + tile_m * 16, R);
          wmma::load_matrix_sync(
              bh, operand_hi + block_k * C + tile_n * 16, C);
          wmma::mma_sync(acc, ah, bh, acc);
          if constexpr (USE_X3) {
            wmma::fragment<wmma::matrix_a, 16, 16, 8,
                           wmma::precision::tf32, wmma::col_major> al;
            wmma::fragment<wmma::matrix_b, 16, 16, 8,
                           wmma::precision::tf32, wmma::row_major> bl;
            wmma::load_matrix_sync(
                al, op_lo + block_k * R + tile_m * 16, R);
            wmma::load_matrix_sync(
                bl, operand_lo + block_k * C + tile_n * 16, C);
            wmma::mma_sync(acc, ah, bl, acc);
            wmma::mma_sync(acc, al, bh, acc);
          }
        }
        wmma::store_matrix_sync(
            result + tile_m * 16 * C + tile_n * 16,
            acc, C, wmma::mem_row_major);
      }
      __syncthreads();

      // Write only rows or columns touched by O.  Mirror the left result to
      // keep the stored matrix exactly symmetric despite tensor accumulation.
      for (int index = tid; index < support_rows * C; index += blockDim.x) {
        const int local_row = index / C;
        const int local_col = index - local_row * C;
        const int row = support_start + local_row;
        const int col = window_start + local_col;
        if (row >= 0 && row < N && col >= 0 && col < N) {
          float value = result[local_row * C + local_col];
          if (local_col >= B && local_col < B + support_rows) {
            const int peer = local_col - B;
            value = 0.5f * (value + result[peer * C + B + local_row]);
          }
          matrix[matrix_base + (long long)row * N + col] = value;
        }
      }
      __syncthreads();
      for (int index = tid; index < C * support_rows; index += blockDim.x) {
        const int local_row = index / support_rows;
        const int local_col = index - local_row * support_rows;
        if (local_row < B || local_row >= B + support_rows) {
          const int row = window_start + local_row;
          const int col = support_start + local_col;
          if (row >= 0 && row < N && col >= 0 && col < N)
            matrix[matrix_base + (long long)row * N + col]
                = result[local_col * C + local_row];
        }
      }
      __threadfence_block();
      __syncthreads();
    }
  }
}
'''


@functools.cache
def compact_kernel(use_x3: bool):
    suffix = "x3" if use_x3 else "x1"
    name = f"e672_p8_compact_wmma_{suffix}"
    source = (
        CUDA_TEMPLATE.replace("__KERNEL_NAME__", name)
        .replace("__USE_X3__", "true" if use_x3 else "false")
    )
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source, name), name)


def reflector_storage(matrix):
    return torch.zeros(
        (matrix.shape[0], 1024, 32, 64),
        device=matrix.device,
        dtype=torch.float32,
    )


@torch.no_grad()
def production_range(matrix, start, end, reflectors=None):
    output = matrix.clone()
    if reflectors is None:
        reflectors = reflector_storage(matrix)
    range_kernel(start, end).launch(
        (matrix.shape[0] * 4, 1, 1),
        (1024, 1, 1),
        (output, reflectors),
    )
    return output, reflectors


@torch.no_grad()
def compact_consumer(matrix, reflectors, panel_columns, use_x3):
    output = matrix.clone()
    compact_kernel(use_x3).launch(
        (matrix.shape[0], 1, 1),
        (256, 1, 1),
        (output, reflectors, matrix.shape[0], panel_columns),
    )
    return output


@torch.no_grad()
def chain_only(matrix):
    output = matrix.clone()
    reflectors = reflector_storage(matrix)
    chain_kernel().launch(
        (matrix.shape[0] * 4, 1, 1),
        (1024, 1, 1),
        (output, reflectors),
    )
    return output, reflectors


def difference(reference, candidate):
    delta = (reference - candidate).abs()
    scale = reference.abs().amax().clamp_min(1.0e-30)
    symmetry = (
        float((candidate - candidate.mT).abs().amax().item())
        if candidate.ndim == 3 and candidate.shape[-1] == candidate.shape[-2]
        else None
    )
    return {
        "max_abs": float(delta.amax().item()),
        "mean_abs": float(delta.mean().item()),
        "relative_max": float((delta.amax() / scale).item()),
        "different_elements": int(torch.count_nonzero(reference != candidate).item()),
        "candidate_finite": bool(torch.isfinite(candidate).all().item()),
        "symmetry_max": symmetry,
    }


def tridiagonal_difference(reference, candidate):
    ref_diag = reference.diagonal(dim1=-2, dim2=-1)
    got_diag = candidate.diagonal(dim1=-2, dim2=-1)
    ref_off = reference.diagonal(offset=-1, dim1=-2, dim2=-1)
    got_off = candidate.diagonal(offset=-1, dim1=-2, dim2=-1)
    return {
        "diagonal": difference(ref_diag, got_diag),
        "off_diagonal": difference(ref_off, got_off),
    }


def elapsed(function):
    clear_l2_cache()
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    begin.record()
    output = function()
    end.record()
    end.synchronize()
    value = float(begin.elapsed_time(end))
    del output
    return value


def timing(functions, pairs):
    for function in functions.values():
        output = function()
        del output
    torch.cuda.synchronize()
    samples = {name: [] for name in functions}
    names = tuple(functions)
    for pair in range(pairs):
        order = names if pair % 2 == 0 else tuple(reversed(names))
        for name in order:
            samples[name].append(elapsed(functions[name]))
        print(f"timing pair={pair + 1}/{pairs}", flush=True)
    return {
        "pairs": pairs,
        "samples_ms": samples,
        "median_ms": {
            name: statistics.median(values) for name, values in samples.items()
        },
    }


@torch.no_grad()
def main():
    result = {
        "experiment": "E672 p8 compact-WMMA B32 chase consumer",
        "expected_submission_sha256": EXPECTED_HASH,
        "submission_modified": False,
        "auxiliary_streams": False,
    }
    error = None
    try:
        watchdog(result, "pre")
        result["environment_before"] = environment_audit()
        band, counts = actual_common_band()
        result["actual_counts"] = counts
        if counts != {"exact": 31, "dense_reduced": 20, "native_band": 11}:
            raise RuntimeError(f"unexpected actual partition {counts}")

        # Compile both precision schedules before correctness/timing.
        compact_kernel(False)
        compact_kernel(True)
        range_kernel(0, 32)
        range_kernel(0, 1022)
        chain_kernel()
        watchdog(result, "after_compile")

        # The mandatory checkpoint gate: production generates valid P/U
        # reflectors; the compact consumer alone replaces their matrix update.
        checkpoint_reference, checkpoint_reflectors = production_range(
            band, 0, 32
        )
        checkpoint_x1 = compact_consumer(
            band, checkpoint_reflectors, 32, False
        )
        checkpoint_x3 = compact_consumer(
            band, checkpoint_reflectors, 32, True
        )
        torch.cuda.synchronize()
        result["checkpoint_0_32"] = {
            "tf32x1": difference(checkpoint_reference, checkpoint_x1),
            "tf32x3": difference(checkpoint_reference, checkpoint_x3),
            "tf32x1_tridiagonal": tridiagonal_difference(
                checkpoint_reference, checkpoint_x1
            ),
            "tf32x3_tridiagonal": tridiagonal_difference(
                checkpoint_reference, checkpoint_x3
            ),
        }
        del checkpoint_reference, checkpoint_x1, checkpoint_x3
        watchdog(result, "mid_checkpoint")

        # Actual batch31 full reflector oracle and full compact consumer.
        full_reference, full_reflectors = production_range(band, 0, 1022)
        full_x1 = compact_consumer(band, full_reflectors, 1022, False)
        full_x3 = compact_consumer(band, full_reflectors, 1022, True)
        torch.cuda.synchronize()
        result["full_actual31_correctness"] = {
            "tf32x1": difference(full_reference, full_x1),
            "tf32x3": difference(full_reference, full_x3),
            "tf32x1_tridiagonal": tridiagonal_difference(full_reference, full_x1),
            "tf32x3_tridiagonal": tridiagonal_difference(full_reference, full_x3),
        }
        del full_x1, full_x3

        result["timing"] = timing(
            {
                "production_full_chase": lambda: production_range(band, 0, 1022),
                "chain_only_producer_floor": lambda: chain_only(band),
                "p8_consumer_tf32x1": lambda: compact_consumer(
                    band, full_reflectors, 1022, False
                ),
                "p8_consumer_tf32x3": lambda: compact_consumer(
                    band, full_reflectors, 1022, True
                ),
            },
            PAIRS,
        )
        medians = result["timing"]["median_ms"]
        baseline = medians["production_full_chase"]
        chain = medians["chain_only_producer_floor"]
        projections = {}
        for label in ("p8_consumer_tf32x1", "p8_consumer_tf32x3"):
            consumer = medians[label]
            # Sum is conservative (no producer/consumer overlap).  Max is the
            # impossible perfect-overlap floor.  A real two-block-lookahead
            # implementation must lie between them plus synchronization cost.
            projections[label] = {
                "consumer_ms": consumer,
                "serial_chain_plus_consumer_ms": chain + consumer,
                "serial_projected_saving_ms": baseline - chain - consumer,
                "perfect_overlap_floor_ms": max(chain, consumer),
                "perfect_overlap_projected_saving_ms": baseline - max(chain, consumer),
            }
        result["component_projection"] = {
            "baseline_ms": baseline,
            "chain_only_producer_floor_ms": chain,
            "variants": projections,
            "dependency_caveat": (
                "Reflectors are dependency-correct production oracles. A real "
                "producer must retain P(c,k+1)->U(c,k), both U predecessors "
                "for P(c+1,k), and the two-spatial-block lookahead edge."
            ),
        }
        result["quantitative_attribution"] = {
            "p8_panels": 128,
            "local_similarity_operators_per_matrix": 2112,
            "local_similarity_operators_actual31": 65472,
            "wmma_mma_per_operator_tf32x1": 288,
            "wmma_mma_per_operator_tf32x3": 864,
            "tf32x1_total_wmma_mma_actual31": 18855936,
            "cause": (
                "The persistent CTA removes launches but serializes 2112 "
                "overlapping spatial operators per matrix. Each operator "
                "rereads/re-writes 128x48 and 48x128 windows and performs "
                "two padded WMMA products; this dominates the original "
                "in-place rank-1 diagonal/cross update."
            ),
        }
        x3_checkpoint = result["checkpoint_0_32"]["tf32x3"]
        x3_full = result["full_actual31_correctness"]["tf32x3"]
        component_gate = bool(
            x3_checkpoint["candidate_finite"]
            and x3_full["candidate_finite"]
            and projections["p8_consumer_tf32x3"]["serial_projected_saving_ms"] >= 3.0
        )
        result["gate"] = {
            "checkpoint_finite": x3_checkpoint["candidate_finite"],
            "full_finite": x3_full["candidate_finite"],
            "serial_projection_saves_at_least_3ms": (
                projections["p8_consumer_tf32x3"]["serial_projected_saving_ms"] >= 3.0
            ),
            "component_gate": component_gate,
            "promotion_candidate": False,
        }
        result["decision"] = (
            "COMPONENT_GO_PRODUCER_NOT_IMPLEMENTED"
            if component_gate
            else "NO_GO_P8_COMPACT_CONSUMER"
        )
        del full_reference
        watchdog(result, "post")
        result["environment_after"] = environment_audit()
    except Exception as exc:
        error = exc
        result["decision"] = "ABORT"
        result["error"] = f"{type(exc).__name__}: {exc}"
        print(result["error"], flush=True)
    finally:
        result["submission_sha256_at_write"] = source_hash()
        OUTPUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({
            "decision": result["decision"],
            "checkpoint": result.get("checkpoint_0_32"),
            "timing": result.get("timing", {}).get("median_ms"),
            "projection": result.get("component_projection"),
            "hash": result["submission_sha256_at_write"],
        }, indent=2), flush=True)
    if error is not None:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
