"""BW482: fuse fixed n192 POTRF and right solve with a Blackwell CTA cluster.

Research only; ``submission.py`` is never edited.  Production launches one
POTRF CTA per 192-square Gram followed by twelve independent TRSM CTAs for the
384 rows.  The candidate uses a four-CTA cluster: rank zero forms the exact
same packed Cholesky factor in shared memory, ranks 1--3 copy it once through
DSM, and every rank solves three 32-row tiles.  This removes the global lower
factor round trip while preserving panel order and FP32 operation order.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import functools
import hashlib
import json
from pathlib import Path
import statistics

import torch

import submission as sub
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
FROZEN_HASH = "0a181f419ce4a5dccd4f4cab078045d9a0d31d71a6b8dfcbef27f6f31ee93dfb"
DECLARED_SEED = 770003
ROTATIONS = (17, 5907, 99173, 20260703)
ORIGINAL_CQR = sub._rankdef_cqr192
CLUSTER = 4
N = 192
ROWS = 384
ROW_TILE = 32
TRI = N * (N + 1) // 2
SHARED_BYTES = (TRI + 1 + N * ROW_TILE) * 4
NAME = "bw482_cqr192_cluster4_fused_factor_solve"


SOURCE = rf'''
#include <cuda_runtime.h>
#include <cooperative_groups.h>
namespace cg = cooperative_groups;

constexpr int N = 192;
constexpr int NN = N * N;
constexpr int TRI = N * (N + 1) / 2;
constexpr int PANEL = 16;
constexpr int ROWS = 32;
constexpr int ROW_COUNT = 384;
constexpr int CLUSTER = 4;

__device__ __forceinline__ int pidx(int row, int column) {{
  return row * (row + 1) / 2 + column;
}}

extern "C" __global__ __cluster_dims__(4, 1, 1) __launch_bounds__(256, 1)
void {NAME}(
    const float* __restrict__ gram,
    const float* __restrict__ matrix,
    float* __restrict__ output,
    int batch,
    float ridge) {{
  cg::cluster_group cluster = cg::this_cluster();
  const int rank = cluster.block_rank();
  const int matrix_id = blockIdx.x / CLUSTER;
  const int tid = threadIdx.x;
  if (matrix_id >= batch) return;

  extern __shared__ __align__(16) unsigned char raw_storage[];
  float* factor = reinterpret_cast<float*>(raw_storage);
  float* diagonal_mean = factor + TRI;
  float* rhs = diagonal_mean + 1;

  if (rank == 0) {{
    const float* source = gram + (long long)matrix_id * NN;
    for (int index = tid; index < NN; index += blockDim.x) {{
      const int row = index / N;
      const int column = index - row * N;
      if (row >= column) factor[pidx(row, column)] = source[index];
    }}
    if (tid == 0) {{
      float total = 0.0f;
      #pragma unroll
      for (int axis = 0; axis < N; ++axis)
        total += source[axis * N + axis];
      *diagonal_mean = total * (1.0f / N);
    }}
    __syncthreads();
    const float shift = ridge * (*diagonal_mean);

    #pragma unroll 1
    for (int panel = 0; panel < N; panel += PANEL) {{
      const int end = panel + PANEL;
      if (tid == 0) {{
        #pragma unroll
        for (int column_offset = 0; column_offset < PANEL; ++column_offset) {{
          const int column = panel + column_offset;
          float diagonal = factor[pidx(column, column)] + shift;
          #pragma unroll
          for (int k_offset = 0; k_offset < PANEL; ++k_offset) {{
            const int k = panel + k_offset;
            if (k >= column) break;
            const float value = factor[pidx(column, k)];
            diagonal = fmaf(-value, value, diagonal);
          }}
          factor[pidx(column, column)] =
              sqrtf(fmaxf(diagonal, 1.0e-30f));
          for (int row = column + 1; row < end; ++row) {{
            float value = factor[pidx(row, column)];
            #pragma unroll
            for (int k_offset = 0; k_offset < PANEL; ++k_offset) {{
              const int k = panel + k_offset;
              if (k >= column) break;
              value = fmaf(-factor[pidx(row, k)],
                           factor[pidx(column, k)], value);
            }}
            factor[pidx(row, column)] =
                value / factor[pidx(column, column)];
          }}
        }}
      }}
      __syncthreads();

      for (int row = end + tid; row < N; row += blockDim.x) {{
        #pragma unroll
        for (int column_offset = 0; column_offset < PANEL; ++column_offset) {{
          const int column = panel + column_offset;
          float value = factor[pidx(row, column)];
          #pragma unroll
          for (int k_offset = 0; k_offset < PANEL; ++k_offset) {{
            const int k = panel + k_offset;
            if (k >= column) break;
            value = fmaf(-factor[pidx(row, k)],
                         factor[pidx(column, k)], value);
          }}
          factor[pidx(row, column)] =
              value / factor[pidx(column, column)];
        }}
      }}
      __syncthreads();

      for (int index = tid; index < NN; index += blockDim.x) {{
        const int row = index / N;
        const int column = index - row * N;
        if (row >= end && column >= end && row >= column) {{
          float value = factor[pidx(row, column)];
          #pragma unroll
          for (int k_offset = 0; k_offset < PANEL; ++k_offset) {{
            const int k = panel + k_offset;
            value = fmaf(-factor[pidx(row, k)],
                         factor[pidx(column, k)], value);
          }}
          factor[pidx(row, column)] = value;
        }}
      }}
      __syncthreads();
    }}
  }}

  cluster.sync();
  float* factor0 = cluster.map_shared_rank(factor, 0);
  if (rank != 0) {{
    for (int index = tid; index < TRI; index += blockDim.x)
      factor[index] = factor0[index];
  }}
  __syncthreads();

  const float* source = matrix + (long long)matrix_id * ROW_COUNT * N;
  float* destination = output + (long long)matrix_id * ROW_COUNT * N;
  constexpr int TILE_COUNT = ROW_COUNT / ROWS;
  for (int tile = rank; tile < TILE_COUNT; tile += CLUSTER) {{
    const int row_base = tile * ROWS;
    for (int index = tid; index < N * ROWS; index += blockDim.x) {{
      const int column = index / ROWS;
      const int local_row = index - column * ROWS;
      rhs[index] = source[(long long)(row_base + local_row) * N + column];
    }}
    __syncthreads();

    #pragma unroll 1
    for (int panel = 0; panel < N; panel += PANEL) {{
      const int end = panel + PANEL;
      if (tid < ROWS) {{
        const int local_row = tid;
        #pragma unroll
        for (int offset = 0; offset < PANEL; ++offset) {{
          const int column = panel + offset;
          float value = rhs[column * ROWS + local_row];
          #pragma unroll
          for (int k_offset = 0; k_offset < PANEL; ++k_offset) {{
            const int k = panel + k_offset;
            if (k >= column) break;
            value = fmaf(-factor[pidx(column, k)],
                         rhs[k * ROWS + local_row], value);
          }}
          rhs[column * ROWS + local_row] =
              value / factor[pidx(column, column)];
        }}
      }}
      __syncthreads();
      const int remaining = (N - end) * ROWS;
      for (int index = tid; index < remaining; index += blockDim.x) {{
        const int column = end + index / ROWS;
        const int local_row = index - (column - end) * ROWS;
        float value = rhs[column * ROWS + local_row];
        #pragma unroll
        for (int k_offset = 0; k_offset < PANEL; ++k_offset) {{
          const int k = panel + k_offset;
          value = fmaf(-factor[pidx(column, k)],
                       rhs[k * ROWS + local_row], value);
        }}
        rhs[column * ROWS + local_row] = value;
      }}
      __syncthreads();
    }}

    for (int index = tid; index < N * ROWS; index += blockDim.x) {{
      const int column = index / ROWS;
      const int local_row = index - column * ROWS;
      destination[(long long)(row_base + local_row) * N + column] = rhs[index];
    }}
    __syncthreads();
  }}
  cluster.sync();
}}
'''


def source_hash() -> str:
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


@functools.cache
def fused_kernel():
    return sub.CUDAKernel(sub._fast_nvrtc_compile(SOURCE, NAME), NAME)


@torch.no_grad()
def fused_factor_solve(
    gram: torch.Tensor, matrix: torch.Tensor, ridge: float
) -> torch.Tensor:
    if tuple(matrix.shape[1:]) != (ROWS, N) or not matrix.is_contiguous():
        raise ValueError("BW482 supports contiguous [batch,384,192] only")
    output = torch.empty_like(matrix)
    fused_kernel().launch(
        (matrix.shape[0] * CLUSTER, 1, 1),
        (256, 1, 1),
        (gram, matrix, output, matrix.shape[0], float(ridge)),
        shared_mem=SHARED_BYTES,
    )
    return output


@torch.no_grad()
def candidate_cqr(
    matrix: torch.Tensor,
    *,
    ridge: float = 1.0e-6,
    gram_precision: str = "highest",
) -> torch.Tensor:
    if tuple(matrix.shape[1:]) != (ROWS, N):
        return ORIGINAL_CQR(
            matrix, ridge=ridge, gram_precision=gram_precision
        )
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision(gram_precision)
    gram = matrix.mT @ matrix
    torch.set_float32_matmul_precision(previous)
    return fused_factor_solve(gram, matrix, ridge)


@contextmanager
def patched(candidate: bool):
    sub._rankdef_cqr192 = candidate_cqr if candidate else ORIGINAL_CQR
    try:
        yield
    finally:
        sub._rankdef_cqr192 = ORIGINAL_CQR


def matrix_for(combined_seed: int | None = None) -> torch.Tensor:
    seed = (
        benchmark_input_seed(DECLARED_SEED)
        if combined_seed is None
        else combined_seed
    )
    return generate_input(640, 512, 0, seed, "rankdef")


def elapsed(function):
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    begin.record()
    output = function()
    end.record()
    end.synchronize()
    return begin.elapsed_time(end), output


def timing(function, repeats: int = 16, warmups: int = 3) -> dict:
    for _ in range(warmups):
        output = function()
        del output
    torch.cuda.synchronize()
    samples = []
    for _ in range(repeats):
        clear_l2_cache()
        value, output = elapsed(function)
        samples.append(value)
        del output
    return {"median_ms": statistics.median(samples), "samples_ms": samples}


def paired(functions: dict[str, object], pairs: int) -> dict:
    for function in functions.values():
        output = function()
        del output
    torch.cuda.synchronize()
    samples = {name: [] for name in functions}
    savings = []
    for pair in range(pairs):
        order = (
            ("production", "candidate")
            if pair % 2 == 0
            else ("candidate", "production")
        )
        local = {}
        for name in order:
            clear_l2_cache()
            value, output = elapsed(functions[name])
            samples[name].append(value)
            local[name] = value
            del output
        savings.append(local["production"] - local["candidate"])
    production = statistics.median(samples["production"])
    candidate = statistics.median(samples["candidate"])
    return {
        "pairs": pairs,
        "production_median_ms": production,
        "candidate_median_ms": candidate,
        "independent_reduction_fraction": 1.0 - candidate / production,
        "paired_saving_median_ms": statistics.median(savings),
        "paired_reduction_fraction": statistics.median(savings) / production,
        "candidate_faster_pairs": sum(value > 0.0 for value in savings),
        "samples_ms": samples,
        "paired_savings_ms": savings,
    }


def capture_assets(matrix: torch.Tensor) -> dict:
    original_cqr = sub._rankdef_cqr192
    original_normalize = sub.normalize_columns_
    assets = {"cqr": [], "normalize": []}

    def cqr(value, **kwargs):
        if tuple(value.shape[1:]) == (ROWS, N):
            assets["cqr"].append((value.detach().clone(), dict(kwargs)))
        return original_cqr(value, **kwargs)

    def normalize(value, *args, **kwargs):
        if tuple(value.shape[1:]) == (ROWS, N):
            assets["normalize"].append(value.detach().clone())
        return original_normalize(value, *args, **kwargs)

    sub._rankdef_cqr192 = cqr
    sub.normalize_columns_ = normalize
    try:
        output = sub.custom_kernel(matrix)
        del output
        torch.cuda.synchronize()
    finally:
        sub._rankdef_cqr192 = original_cqr
        sub.normalize_columns_ = original_normalize
    if len(assets["cqr"]) != 3:
        raise RuntimeError(f"expected three CQR192 calls, got {len(assets['cqr'])}")
    return assets


def phase_ledger(assets: dict, repeats: int) -> dict:
    calls = []
    for index, (matrix, kwargs) in enumerate(assets["cqr"]):
        previous = torch.get_float32_matmul_precision()
        torch.set_float32_matmul_precision(kwargs.get("gram_precision", "high"))
        gram = matrix.mT @ matrix
        torch.set_float32_matmul_precision(previous)
        lower = torch.empty_like(gram)
        sub._rankdef_potrf192_kernel().launch(
            (matrix.shape[0], 1, 1),
            (256, 1, 1),
            (gram, lower, matrix.shape[0], float(kwargs.get("ridge", 1e-6))),
            shared_mem=(sub._RANKDEF_N192_TRI + 1) * 4,
        )

        def gram_fn():
            old = torch.get_float32_matmul_precision()
            torch.set_float32_matmul_precision(kwargs.get("gram_precision", "high"))
            output = matrix.mT @ matrix
            torch.set_float32_matmul_precision(old)
            return output

        def potrf_fn():
            output = torch.empty_like(gram)
            sub._rankdef_potrf192_kernel().launch(
                (matrix.shape[0], 1, 1),
                (256, 1, 1),
                (gram, output, matrix.shape[0], float(kwargs.get("ridge", 1e-6))),
                shared_mem=(sub._RANKDEF_N192_TRI + 1) * 4,
            )
            return output

        calls.append({
            "call": index,
            "inclusive": timing(
                lambda m=matrix, k=kwargs: ORIGINAL_CQR(m, **k), repeats
            ),
            "gram": timing(gram_fn, repeats),
            "potrf": timing(potrf_fn, repeats),
            "trsm": timing(
                lambda m=matrix, l=lower: sub._rankdef_right_solve192(m, l),
                repeats,
            ),
            "fused_factor_solve": timing(
                lambda g=gram, m=matrix, k=kwargs: fused_factor_solve(
                    g, m, float(k.get("ridge", 1e-6))
                ),
                repeats,
            ),
        })
    normalizations = [
        timing(lambda m=matrix: sub.normalize_columns_(m), repeats)
        for matrix in assets["normalize"]
    ]
    return {"cqr192": calls, "normalization": normalizations}


def output_difference(production, candidate):
    return {
        "vectors_max_abs": float((production[0] - candidate[0]).abs().amax()),
        "values_max_abs": float((production[1] - candidate[1]).abs().amax()),
        "vectors_bitwise_equal": bool(torch.equal(production[0], candidate[0])),
        "values_bitwise_equal": bool(torch.equal(production[1], candidate[1])),
    }


@torch.no_grad()
def raw_call(matrix: torch.Tensor, candidate: bool):
    with patched(candidate):
        return sub._rankdef_eigh_512_guarded(matrix)


@torch.no_grad()
def parent_call(matrix: torch.Tensor, candidate: bool):
    with patched(candidate):
        return sub.custom_kernel(matrix)


def traced_parent(matrix: torch.Tensor, candidate: bool):
    original = sub.torch.linalg.eigh
    shapes = []

    def wrapper(value, *args, **kwargs):
        shapes.append(list(value.shape))
        return original(value, *args, **kwargs)

    sub.torch.linalg.eigh = wrapper
    try:
        output = parent_call(matrix, candidate)
    finally:
        sub.torch.linalg.eigh = original
    return output, shapes


@torch.no_grad()
def audit_case(label: str, matrix: torch.Tensor) -> dict:
    production_raw = raw_call(matrix, False)
    candidate_raw = raw_call(matrix, True)
    production_raw_check = check_implementation(matrix, production_raw)
    candidate_raw_check = check_implementation(matrix, candidate_raw)
    production_parent, production_shapes = traced_parent(matrix, False)
    candidate_parent, candidate_shapes = traced_parent(matrix, True)
    parent_check = check_implementation(matrix, candidate_parent)
    return {
        "label": label,
        "production_raw_checker": [bool(production_raw_check[0]), production_raw_check[1]],
        "candidate_raw_checker": [bool(candidate_raw_check[0]), candidate_raw_check[1]],
        "candidate_parent_checker": [bool(parent_check[0]), parent_check[1]],
        "raw_difference": output_difference(production_raw, candidate_raw),
        "parent_difference": output_difference(production_parent, candidate_parent),
        "production_torch_eigh_shapes": production_shapes,
        "candidate_torch_eigh_shapes": candidate_shapes,
        "guard_call_shapes_equal": production_shapes == candidate_shapes,
    }


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase-repeats", type=int, default=16)
    parser.add_argument("--stage-pairs", type=int, default=24)
    parser.add_argument("--parent-pairs", type=int, default=32)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "results" / "bw482_rankdef_cqr192_cluster_fused.json",
    )
    args = parser.parse_args()
    before = source_hash()
    if before != FROZEN_HASH:
        raise RuntimeError(f"source drift: expected {FROZEN_HASH}, got {before}")
    current = int(torch.cuda.current_stream().cuda_stream)
    default = int(torch.cuda.default_stream().cuda_stream)
    if current != default:
        raise RuntimeError("BW482 requires the default CUDA stream")

    actual = matrix_for()
    assets = capture_assets(actual)
    print("phase ledger", flush=True)
    ledger = phase_ledger(assets, args.phase_repeats)

    stage_calls = []
    total_paired_saving = 0.0
    all_bitwise = True
    for index, (matrix, kwargs) in enumerate(assets["cqr"]):
        functions = {
            "production": lambda m=matrix, k=kwargs: ORIGINAL_CQR(m, **k),
            "candidate": lambda m=matrix, k=kwargs: candidate_cqr(m, **k),
        }
        print(f"stage {index}", flush=True)
        row = paired(functions, args.stage_pairs)
        production = functions["production"]()
        candidate = functions["candidate"]()
        row["max_abs_difference"] = float((production - candidate).abs().amax())
        row["bitwise_equal"] = bool(torch.equal(production, candidate))
        total_paired_saving += row["paired_saving_median_ms"]
        all_bitwise &= row["bitwise_equal"]
        stage_calls.append(row)

    required_parent_saving = 30.7128 * 0.005
    stage_gate = total_paired_saving >= required_parent_saving and all_bitwise
    result = {
        "experiment": "BW482 rankdef CQR192 cluster4 fused factor/solve",
        "submission_sha256_before": before,
        "device": {
            "logical_index": torch.cuda.current_device(),
            "name": torch.cuda.get_device_name(),
            "uuid": str(torch.cuda.get_device_properties(0).uuid),
            "current_stream": current,
            "default_stream": default,
        },
        "candidate": {
            "cluster_ctas": CLUSTER,
            "shared_bytes_per_cta": SHARED_BYTES,
            "shape": [640, ROWS, N],
            "math": "same panel16 packed POTRF and panel16/row32 TRSM",
            "removed": "global lower-factor write and twelve-CTA reread",
        },
        "phase_ledger": ledger,
        "stage_calls": stage_calls,
        "stage_sum_paired_saving_ms": total_paired_saving,
        "required_parent_saving_ms": required_parent_saving,
        "stage_gate": stage_gate,
        "case_audit": [],
        "parent_32_pair_ab": None,
    }

    if stage_gate:
        cases = [("actual", actual)]
        for rotation in ROTATIONS:
            cases.append((
                f"rotation_{rotation}",
                matrix_for(_combine(DECLARED_SEED, rotation)),
            ))
        for label, matrix in cases:
            print(f"audit {label}", flush=True)
            result["case_audit"].append(audit_case(label, matrix))
        guard_gate = all(
            row["candidate_parent_checker"][0]
            and row["raw_difference"]["vectors_bitwise_equal"]
            and row["raw_difference"]["values_bitwise_equal"]
            and row["parent_difference"]["vectors_bitwise_equal"]
            and row["parent_difference"]["values_bitwise_equal"]
            and row["guard_call_shapes_equal"]
            for row in result["case_audit"]
        )
        result["guard_gate"] = guard_gate
        if guard_gate:
            print("parent32", flush=True)
            result["parent_32_pair_ab"] = paired(
                {
                    "production": lambda: parent_call(actual, False),
                    "candidate": lambda: parent_call(actual, True),
                },
                args.parent_pairs,
            )
    else:
        result["guard_gate"] = None

    parent_pass = bool(
        result["parent_32_pair_ab"]
        and result["parent_32_pair_ab"]["paired_saving_median_ms"]
        >= required_parent_saving
        and result["parent_32_pair_ab"]["candidate_faster_pairs"]
        >= 24
    )
    result["decision"] = (
        "PROMOTE" if stage_gate and result.get("guard_gate") and parent_pass
        else "REJECT_STAGE_AMDAHL_GUARD_OR_PARENT"
    )
    after = source_hash()
    result["submission_sha256_after"] = after
    result["submission_modified"] = after != before
    if after != before:
        raise RuntimeError(f"submission changed during run: {before} -> {after}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({
        "stage_sum_paired_saving_ms": total_paired_saving,
        "required_parent_saving_ms": required_parent_saving,
        "stage_gate": stage_gate,
        "guard_gate": result.get("guard_gate"),
        "parent": None if result["parent_32_pair_ab"] is None else {
            key: value for key, value in result["parent_32_pair_ab"].items()
            if key not in ("samples_ms", "paired_savings_ms")
        },
        "decision": result["decision"],
        "hash": after,
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
