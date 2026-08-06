"""E770 fixed-shape CUDA inertia prototype for block-secular n1024 roots."""

from __future__ import annotations

import functools
import hashlib
import json
from pathlib import Path
import statistics
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import submission as sub
from reference import check_implementation
from research import e756_block_secular1024_math as base
from research import e765_block_secular_deflation as pole
from research.e757_block_secular_cluster_repair import setup
from utils import clear_l2_cache


EXPECTED_HASH = "2d93f7dc0c55ceee0148e237e4c7ca8e06b3c7f6bbcc42548790a26c34692f9b"
RESULT_PATH = ROOT / "results/e770_block_secular_inertia_cuda.json"
SYMBOL = "e770_block_secular_inertia_fp64"
STEPS = 38


CUDA_SOURCE = rf'''
#include <cuda_runtime.h>

extern "C" __global__ __launch_bounds__(256, 2)
void {SYMBOL}(
    const double* __restrict__ shifts,
    const double* __restrict__ diagonal,
    const double* __restrict__ weights,
    const double* __restrict__ coupling,
    int* __restrict__ counts,
    int batch) {{
  constexpr int N = 1024;
  constexpr int R = 64;
  constexpr double ALPHA = 0.6403882032022076;
  const int program = (int)blockIdx.x;
  const int matrix = program / N;
  const int shift_index = program - matrix * N;
  const int tid = (int)threadIdx.x;
  if (matrix >= batch) return;
  const double shift = shifts[(long long)matrix * N + shift_index];
  const long long diagonal_base = (long long)matrix * N;
  const long long weight_base = (long long)matrix * N * R;

  __shared__ double reciprocal[N];
  __shared__ double a[R * R];
  __shared__ int reduction[256];
  __shared__ int pivot_kind;
  __shared__ int pivot_p;
  __shared__ int pivot_q;
  __shared__ int positive;
  __shared__ int finished;

  int local_poles = 0;
  for (int row = tid; row < N; row += blockDim.x) {{
    const double denominator = diagonal[diagonal_base + row] - shift;
    reciprocal[row] = 1.0 / denominator;
    local_poles += denominator < 0.0;
  }}
  reduction[tid] = local_poles;
  if (tid == 0) {{
    positive = 0;
    finished = 0;
  }}
  __syncthreads();
  for (int stride = 128; stride > 0; stride >>= 1) {{
    if (tid < stride) reduction[tid] += reduction[tid + stride];
    __syncthreads();
  }}

  // Current block-secular factors have disjoint left/right 32-column row
  // support.  Cross blocks are exactly coupling; only the two symmetric
  // 32x32 Gram blocks require the rational accumulation.
  for (int linear = tid; linear < R * R; linear += blockDim.x) {{
    const int row = linear / R;
    const int column = linear - row * R;
    if (row <= column) {{
      double value = coupling[(long long)row * R + column];
      if ((row < 32) == (column < 32)) {{
        #pragma unroll 1
        for (int pole_index = 0; pole_index < N; ++pole_index) {{
          const double left = weights[
              weight_base + (long long)pole_index * R + row];
          const double right = weights[
              weight_base + (long long)pole_index * R + column];
          value = fma(left * reciprocal[pole_index], right, value);
        }}
      }}
      a[row * R + column] = value;
      a[column * R + row] = value;
    }}
  }}
  __syncthreads();

  int k = 0;
  while (k < R) {{
    if (tid == 0) {{
      double max_diagonal = 0.0;
      double max_off = 0.0;
      int diagonal_index = k;
      int off_p = k;
      int off_q = k < R - 1 ? k + 1 : k;
      for (int row = k; row < R; ++row) {{
        const double diagonal_value = a[row * R + row];
        const double magnitude = diagonal_value < 0.0
            ? -diagonal_value : diagonal_value;
        if (magnitude > max_diagonal) {{
          max_diagonal = magnitude;
          diagonal_index = row;
        }}
        for (int column = row + 1; column < R; ++column) {{
          const double off_value = a[row * R + column];
          const double off = off_value < 0.0 ? -off_value : off_value;
          if (off > max_off) {{
            max_off = off;
            off_p = row;
            off_q = column;
          }}
        }}
      }}
      if (max_diagonal == 0.0 && max_off == 0.0) {{
        finished = 1;
        pivot_kind = 0;
      }} else if (k == R - 1 || max_diagonal >= ALPHA * max_off) {{
        pivot_kind = 1;
        pivot_p = diagonal_index;
        pivot_q = diagonal_index;
      }} else {{
        pivot_kind = 2;
        pivot_p = off_p;
        pivot_q = off_q;
      }}
    }}
    __syncthreads();
    if (finished) break;

    int p = pivot_p;
    int q = pivot_q;
    if (p != k) {{
      if (tid < R) {{
        const double temporary = a[k * R + tid];
        a[k * R + tid] = a[p * R + tid];
        a[p * R + tid] = temporary;
      }}
      __syncthreads();
      if (tid < R) {{
        const double temporary = a[tid * R + k];
        a[tid * R + k] = a[tid * R + p];
        a[tid * R + p] = temporary;
      }}
      __syncthreads();
      if (q == k) q = p;
    }}

    if (pivot_kind == 1) {{
      const double pivot = a[k * R + k];
      if (tid == 0) positive += pivot > 0.0;
      const int trailing = R - k - 1;
      for (int linear = tid; linear < trailing * trailing;
           linear += blockDim.x) {{
        const int local_row = linear / trailing;
        const int local_column = linear - local_row * trailing;
        if (local_row <= local_column) {{
          const int row = k + 1 + local_row;
          const int column = k + 1 + local_column;
          const double value = a[row * R + column]
              - a[row * R + k] * a[k * R + column] / pivot;
          a[row * R + column] = value;
          a[column * R + row] = value;
        }}
      }}
      k += 1;
      __syncthreads();
    }} else {{
      if (q != k + 1) {{
        if (tid < R) {{
          const double temporary = a[(k + 1) * R + tid];
          a[(k + 1) * R + tid] = a[q * R + tid];
          a[q * R + tid] = temporary;
        }}
        __syncthreads();
        if (tid < R) {{
          const double temporary = a[tid * R + k + 1];
          a[tid * R + k + 1] = a[tid * R + q];
          a[tid * R + q] = temporary;
        }}
        __syncthreads();
      }}
      const double b00 = a[k * R + k];
      const double b01 = a[k * R + k + 1];
      const double b11 = a[(k + 1) * R + k + 1];
      const double determinant = b00 * b11 - b01 * b01;
      if (tid == 0) {{
        if (determinant < 0.0) {{
          positive += 1;
        }} else if (determinant > 0.0) {{
          positive += (b00 + b11) > 0.0 ? 2 : 0;
        }} else {{
          positive += (b00 + b11) > 0.0 ? 1 : 0;
        }}
      }}
      const double inverse00 = b11 / determinant;
      const double inverse01 = -b01 / determinant;
      const double inverse11 = b00 / determinant;
      const int trailing = R - k - 2;
      for (int linear = tid; linear < trailing * trailing;
           linear += blockDim.x) {{
        const int local_row = linear / trailing;
        const int local_column = linear - local_row * trailing;
        if (local_row <= local_column) {{
          const int row = k + 2 + local_row;
          const int column = k + 2 + local_column;
          const double left0 = a[row * R + k];
          const double left1 = a[row * R + k + 1];
          const double right0 = a[k * R + column];
          const double right1 = a[(k + 1) * R + column];
          const double update = left0 * (
              inverse00 * right0 + inverse01 * right1)
              + left1 * (
                  inverse01 * right0 + inverse11 * right1);
          const double value = a[row * R + column] - update;
          a[row * R + column] = value;
          a[column * R + row] = value;
        }}
      }}
      k += 2;
      __syncthreads();
    }}
  }}
  if (tid == 0) {{
    counts[(long long)matrix * N + shift_index] =
        reduction[0] + positive - 32;
  }}
}}
'''


def source_hash() -> str:
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def watchdog(stage: str) -> None:
    observed = source_hash()
    if observed != EXPECTED_HASH:
        raise RuntimeError(f"source drift at {stage}: {observed}")


@functools.cache
def inertia_kernel():
    return sub.CUDAKernel(
        sub._fast_nvrtc_compile(CUDA_SOURCE, SYMBOL), SYMBOL
    )


@torch.no_grad()
def cuda_inertia(shifts, diagonal, weights, coupling):
    if shifts.ndim == 1:
        shifts = shifts[None]
        diagonal = diagonal[None]
        weights = weights[None]
        squeeze = True
    else:
        squeeze = False
    batch = shifts.shape[0]
    counts = torch.empty(
        (batch, 1024), device=shifts.device, dtype=torch.int32
    )
    inertia_kernel().launch(
        (batch * 1024, 1, 1),
        (256, 1, 1),
        (shifts, diagonal, weights, coupling, counts, batch),
    )
    return counts[0] if squeeze else counts


def factors(matrix, q0, q1, l0, l1):
    corner = matrix[480:512, 512:544].double()
    weights = torch.zeros(
        (1024, 64), device=matrix.device, dtype=torch.float64
    )
    weights[:512, :32] = q0[480:512].mT.double()
    weights[512:, 32:] = q1[:32].mT.double() @ corner.mT
    diagonal = torch.cat((l0, l1)).double()
    order = diagonal.argsort()
    return diagonal[order].contiguous(), weights[order].contiguous()


def initial_interval(matrix, diagonal):
    target = torch.arange(1024, device=matrix.device)
    lower = diagonal[(target - 64).clamp(0, 1023)].clone()
    upper = diagonal[(target + 64).clamp(0, 1023)].clone()
    radius = matrix.double().abs().sum(dim=1)
    lower[:64] = float((matrix.diagonal().double() - radius).min()) - 1.0
    upper[-64:] = float((matrix.diagonal().double() + radius).max()) + 1.0
    lower -= 1.0e-10
    upper += 1.0e-10
    return target, lower, upper


@torch.no_grad()
def validate_trajectory(matrix, diagonal, weights, coupling):
    target, reference_lower, reference_upper = initial_interval(matrix, diagonal)
    candidate_lower = reference_lower.clone()
    candidate_upper = reference_upper.clone()
    rows = []
    mismatch_rows = []
    for step in range(STEPS):
        reference_midpoint = 0.5 * (reference_lower + reference_upper)
        reference_count = base.secular_inertia(
            reference_midpoint, diagonal, weights, coupling
        )
        candidate_on_reference = cuda_inertia(
            reference_midpoint, diagonal, weights, coupling
        ).long()
        candidate_midpoint = 0.5 * (candidate_lower + candidate_upper)
        candidate_count = cuda_inertia(
            candidate_midpoint, diagonal, weights, coupling
        ).long()
        mismatch = torch.nonzero(
            candidate_on_reference != reference_count, as_tuple=False
        )[:, 0]
        details = []
        for index in mismatch[:32].cpu().tolist():
            pole_distance = float(
                (diagonal - reference_midpoint[index]).abs().amin().item()
            )
            details.append({
                "step": step,
                "target": index,
                "shift": float(reference_midpoint[index].item()),
                "reference_count": int(reference_count[index].item()),
                "candidate_count": int(candidate_on_reference[index].item()),
                "nearest_pole_distance": pole_distance,
            })
        mismatch_rows.extend(details)
        rows.append({
            "step": step,
            "mismatch_count": int(mismatch.numel()),
            "mismatches": details,
        })
        reference_lower = torch.where(
            reference_count <= target, reference_midpoint, reference_lower
        )
        reference_upper = torch.where(
            reference_count <= target, reference_upper, reference_midpoint
        )
        candidate_lower = torch.where(
            candidate_count <= target, candidate_midpoint, candidate_lower
        )
        candidate_upper = torch.where(
            candidate_count <= target, candidate_upper, candidate_midpoint
        )
        print(
            f"step={step + 1:02d}/{STEPS} mismatch={int(mismatch.numel())}",
            flush=True,
        )
        if mismatch_rows:
            break
    reference_roots = 0.5 * (reference_lower + reference_upper)
    candidate_roots = 0.5 * (candidate_lower + candidate_upper)
    return {
        "steps_completed": len(rows),
        "steps": rows,
        "mismatch_count": sum(row["mismatch_count"] for row in rows),
        "mismatches": mismatch_rows,
        "reference_interval_max": float(
            (reference_upper - reference_lower).amax().item()
        ),
        "candidate_interval_max": float(
            (candidate_upper - candidate_lower).amax().item()
        ),
        "root_max_abs_difference": float(
            (reference_roots - candidate_roots).abs().amax().item()
        ),
    }, candidate_roots, candidate_lower, candidate_upper


@torch.no_grad()
def candidate_roots(matrix, diagonal, weights, coupling):
    target, lower, upper = initial_interval(matrix, diagonal)
    for _ in range(STEPS):
        midpoint = 0.5 * (lower + upper)
        count = cuda_inertia(midpoint, diagonal, weights, coupling).long()
        lower = torch.where(count <= target, midpoint, lower)
        upper = torch.where(count <= target, upper, midpoint)
    return 0.5 * (lower + upper), float((upper - lower).amax().item())


def timed(function):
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


@torch.no_grad()
def main():
    watchdog("startup")
    if int(torch.cuda.current_stream().cuda_stream) != int(
        torch.cuda.default_stream().cuda_stream
    ):
        raise RuntimeError("default stream required")
    result = {
        "experiment": "E770 block-secular fixed FP64 CUDA inertia",
        "submission_sha256": EXPECTED_HASH,
        "cuda": {
            "symbol": SYMBOL,
            "symbol_occurrences": CUDA_SOURCE.count(SYMBOL),
            "grid": "one CTA per shift",
            "block_threads": 256,
            "precision": "FP64 Gram and symmetric full-pivot 1x1/2x2 LDL inertia",
            "secondary_streams": False,
        },
        "economics": {
            "production_exact31_ms": 43.194,
            "fixed_premerge_ms": 22.915,
            "root_plus_vector_budget_to_beat_production_ms": 20.28,
            "root_plus_vector_budget_for_5ms_saving_ms": 15.28,
            "root_plus_vector_budget_for_10ms_saving_ms": 10.28,
            "budget_source": "E775 bitwise-safe cluster4 half-solver chase",
        },
        "decision": "RUNNING",
    }
    inertia_kernel()
    exact, native, dense, panels, band, q0, q1, l0, l1, coupling = setup()
    index = torch.arange(1024, device=band.device)
    keep = (index[:, None] - index[None, :]).abs() <= 32
    truncated = torch.where(keep[None], band, 0.0)
    diagonal, weights = factors(
        truncated[0], q0[0], q1[0], l0[0], l1[0]
    )
    cross_support = (
        weights[:, :32].abs().amax(dim=1)
        * weights[:, 32:].abs().amax(dim=1)
    )
    result["factor_structure"] = {
        "cross_support_max": float(cross_support.amax().item()),
        "disjoint_32_column_support": bool(
            (cross_support == 0.0).all().item()
        ),
    }
    trajectory, roots, lower, upper = validate_trajectory(
        truncated[0], diagonal, weights, coupling
    )
    result["single_matrix_trajectory"] = trajectory
    write_early = dict(result)
    RESULT_PATH.write_text(json.dumps(write_early, indent=2) + "\n")
    if trajectory["mismatch_count"] == 0 and trajectory["steps_completed"] == STEPS:
        original_roots = pole.roots64
        pole.roots64 = lambda matrix, d, w, c: candidate_roots(matrix, d, w, c)
        try:
            q, values, interval, deflated, initial_orthogonality = pole.solve_one(
                truncated[0], q0[0], q1[0], l0[0], l1[0], coupling
            )
        finally:
            pole.roots64 = original_roots
        solve_check = check_implementation(
            truncated[:1], (q[None], values[None])
        )
        result["solve_one"] = {
            "checker": list(solve_check),
            "interval": interval,
            "deflated": deflated,
            "initial_orthogonality": initial_orthogonality,
        }
    else:
        result["solve_one"] = None

    single_time = timed(
        lambda: candidate_roots(truncated[0], diagonal, weights, coupling)
    )
    result["single_matrix_roots38_ms"] = single_time
    # A 1024-CTA single-matrix grid already saturates the device.  Batch31
    # performs 31x the same CTA work, so its elapsed time cannot beat this
    # measured single-matrix wall time; use it as a conservative lower bound
    # before launching 1.2 million CTAs when the direct-close gate is crossed.
    result["batch31_roots38_lower_bound_ms"] = single_time
    if single_time <= 12.0 and trajectory["mismatch_count"] == 0:
        diagonals = []
        weight_rows = []
        for matrix in range(band.shape[0]):
            local_d, local_w = factors(
                truncated[matrix], q0[matrix], q1[matrix],
                l0[matrix], l1[matrix]
            )
            diagonals.append(local_d)
            weight_rows.append(local_w)
        diagonals = torch.stack(diagonals)
        weight_rows = torch.stack(weight_rows)
        targets = torch.arange(1024, device=band.device)[None]
        lower_rows = []
        upper_rows = []
        for matrix in range(band.shape[0]):
            _, local_lower, local_upper = initial_interval(
                truncated[matrix], diagonals[matrix]
            )
            lower_rows.append(local_lower)
            upper_rows.append(local_upper)
        initial_lower = torch.stack(lower_rows)
        initial_upper = torch.stack(upper_rows)

        def batch_roots():
            local_lower = initial_lower.clone()
            local_upper = initial_upper.clone()
            for _ in range(STEPS):
                midpoint = 0.5 * (local_lower + local_upper)
                count = cuda_inertia(
                    midpoint, diagonals, weight_rows, coupling
                ).long()
                local_lower = torch.where(
                    count <= targets, midpoint, local_lower
                )
                local_upper = torch.where(
                    count <= targets, local_upper, midpoint
                )
            return 0.5 * (local_lower + local_upper)

        result["batch31_roots38_ms"] = timed(batch_roots)
    else:
        result["batch31_roots38_ms"] = None

    roots_time = (
        result["batch31_roots38_ms"]
        if result["batch31_roots38_ms"] is not None
        else result["batch31_roots38_lower_bound_ms"]
    )
    result["economics"]["roots_time_or_lower_bound_ms"] = roots_time
    result["economics"]["remaining_vector_budget_for_5ms_saving_ms"] = (
        15.28 - roots_time
    )
    result["economics"]["remaining_vector_budget_for_10ms_saving_ms"] = (
        10.28 - roots_time
    )
    result["structure_conclusion"] = {
        "form": "[[A,I],[I,B]]",
        "schur_identity": "inertia(S)=inertia(A)+inertia(B-A^-1)",
        "impact": (
            "reduces only the terminal 64x64 inertia to 32x32 work; "
            "it does not reduce the dominant rational-Gram construction "
            "over 1024 poles for every shift and every bisection round"
        ),
        "existing_fp32_batch31_gram_only_ms_per_round": 8.152671813964844,
        "existing_fp32_batch31_gram_only_projected_roots38_ms": (
            309.80152893066406
        ),
        "existing_evidence": "results/e769_secular_gram_kernel.json",
    }
    correct = bool(
        trajectory["mismatch_count"] == 0
        and trajectory["steps_completed"] == STEPS
        and result["solve_one"] is not None
        and result["solve_one"]["checker"][0]
    )
    if roots_time > 20.28:
        result["decision"] = "NO_GO_OVER_UPDATED_BREAK_EVEN_BUDGET"
    elif not correct:
        result["decision"] = "NO_GO_COUNT_OR_SOLVE"
    elif roots_time <= 8.0:
        result["decision"] = "ROOTS_ECONOMIC_GO"
    else:
        result["decision"] = "NO_GO_ROOTS_OVER_8MS"
    result["submission_sha256_at_finish"] = source_hash()
    RESULT_PATH.write_text(json.dumps(result, indent=2) + "\n")
    watchdog("finish")
    print(json.dumps({
        "trajectory": trajectory,
        "solve_one": result["solve_one"],
        "single_matrix_roots38_ms": single_time,
        "batch31_roots38_ms": result["batch31_roots38_ms"],
        "economics": result["economics"],
        "decision": result["decision"],
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
