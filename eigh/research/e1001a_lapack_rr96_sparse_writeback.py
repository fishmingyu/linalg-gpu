"""E1001a: sparse in-place LAPACK rank-96 rotate/writeback.

The fixed LAPACK-even route supplies a fresh 512-column ``base_q``.  When the
96 repaired eigenvalues remain inside the 96 selected target slots, the full
512-column order kernel is unnecessary: sort only the selected indices and
write repaired column j into sorted target slot j.  Unselected columns stay
in place.

The build kernel validates this invariant on device by constructing the direct
512-value output and requiring strict monotonicity.  A failed predicate takes
an exact full sort, then a second row-tiled kernel performs the rare arbitrary
permutation safely through shared row buffers.  There is no host-visible
branch, secondary stream, or CUDA timing event.

Research-only.  ``submission.py`` is source locked and never modified.
"""

from __future__ import annotations

from contextlib import contextmanager
import functools
import hashlib
import json
from pathlib import Path
import statistics
import time

import torch

import submission as sub
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "e33fa8517eeb50659ec8d0c930d4aeb15f3d4a5a0a49a49b598dd2c40a8ebb59"
OUTPUT = ROOT / "results/e1001a_lapack_rr96_sparse_writeback_e33fa851.json"
NAME = "e1001a_rr96_sparse_writeback"
APPLY_NAME = "e1001a_rr96_sparse_fallback_apply"
DECLARED = 780001
STANDARD_ROTATIONS = (17, 5907, 99173, 20260703)
REQUIRED_ROTATION = (271828,)
EXTRA_ROTATIONS = (
    1,
    2,
    3,
    5,
    7,
    11,
    13,
    31,
    42,
    127,
    257,
    1021,
    7919,
    65536,
    104729,
    314159,
)
ROTATIONS = STANDARD_ROTATIONS + REQUIRED_ROTATION + EXTRA_ROTATIONS
ORIGINAL = sub._lapack_rr96_rotate_order
CAPTURED = None
LAST_FLAGS = None


SOURCE = rf'''
extern "C" __global__ __launch_bounds__(256, 2)
void {NAME}(
    float* __restrict__ base_q,
    const float* __restrict__ projected,
    const float* __restrict__ repaired,
    const long long* __restrict__ indices,
    const float* __restrict__ local_values,
    float* __restrict__ output_values,
    int* __restrict__ output_order,
    int* __restrict__ output_slots,
    int* __restrict__ fallback_flags,
    int batch) {{
  constexpr int N = 512;
  constexpr int R = 96;
  constexpr int P = 128;
  const int matrix = (int)blockIdx.x;
  const int tid = (int)threadIdx.x;
  if (matrix >= batch) return;
  const long long q_base = (long long)matrix * N * N;
  const long long repair_base = (long long)matrix * N * R;
  const long long index_base = (long long)matrix * R;
  const long long map_base = (long long)matrix * N;

  __shared__ int targets[P];
  __shared__ int repair_slot[N];
  __shared__ float sort_values[N];
  __shared__ int sort_sources[N];
  __shared__ int direct_valid;

  if (tid < P)
    targets[tid] = tid < R ? (int)indices[index_base + tid] : N + tid;
  #pragma unroll
  for (int half = 0; half < 2; ++half) {{
    const int column = tid + half * 256;
    repair_slot[column] = -1;
    sort_values[column] =
        projected[q_base + (long long)column * N + column];
    sort_sources[column] = column;
  }}
  if (tid == 0) direct_valid = 1;
  __syncthreads();
  if (tid < R)
    repair_slot[(int)indices[index_base + tid]] = tid;
  __syncthreads();
  #pragma unroll
  for (int half = 0; half < 2; ++half) {{
    const int column = tid + half * 256;
    output_slots[map_base + column] = repair_slot[column];
  }}

  // Sort only the 96 target slots.  Padding values exceed every valid index.
  for (int width = 2; width <= P; width <<= 1) {{
    for (int stride = width >> 1; stride > 0; stride >>= 1) {{
      if (tid < P) {{
        const int peer = tid ^ stride;
        if (peer > tid) {{
          const int left = targets[tid];
          const int right = targets[peer];
          const bool ascending = (tid & width) == 0;
          const bool swap = ascending ? left > right : left < right;
          if (swap) {{
            targets[tid] = right;
            targets[peer] = left;
          }}
        }}
      }}
      __syncthreads();
    }}
  }}

  if (tid < R)
    sort_values[targets[tid]] = local_values[index_base + tid];
  __syncthreads();

  // Strict monotonicity proves that the full stable source sort maps repair
  // column j to sorted selected slot j and leaves every unselected slot fixed.
  #pragma unroll
  for (int half = 0; half < 2; ++half) {{
    const int column = tid + half * 256;
    if (column + 1 < N && !(sort_values[column] < sort_values[column + 1]))
      atomicExch(&direct_valid, 0);
  }}
  __syncthreads();
  fallback_flags[matrix] = direct_valid ? 0 : 1;

  if (direct_valid) {{
    #pragma unroll
    for (int half = 0; half < 2; ++half) {{
      const int column = tid + half * 256;
      output_values[(long long)matrix * N + column] = sort_values[column];
    }}
    for (int linear = tid; linear < N * R; linear += blockDim.x) {{
      const int row = linear / R;
      const int rank = linear - row * R;
      const int target = targets[rank];
      base_q[q_base + (long long)row * N + target] =
          repaired[repair_base + (long long)row * R + rank];
    }}
    return;
  }}

  // Rare validity fallback: reproduce the production source-associated full
  // bitonic sort exactly, then permute one row at a time through shared memory
  // so arbitrary cycles are safe while output aliases base_q.
  #pragma unroll
  for (int half = 0; half < 2; ++half) {{
    const int column = tid + half * 256;
    const int slot = repair_slot[column];
    sort_values[column] = slot >= 0
        ? local_values[index_base + slot]
        : projected[q_base + (long long)column * N + column];
    sort_sources[column] = column;
  }}
  __syncthreads();
  for (int width = 2; width <= N; width <<= 1) {{
    for (int stride = width >> 1; stride > 0; stride >>= 1) {{
      const int group = tid / stride;
      const int offset = tid - group * stride;
      const int left = group * (2 * stride) + offset;
      const int right = left + stride;
      const float left_value = sort_values[left];
      const float right_value = sort_values[right];
      const int left_source = sort_sources[left];
      const int right_source = sort_sources[right];
      const bool ascending = (left & width) == 0;
      const bool greater = (left_value > right_value)
          || (left_value == right_value && left_source > right_source);
      const bool swap = ascending ? greater : !greater;
      if (swap) {{
        sort_values[left] = right_value;
        sort_values[right] = left_value;
        sort_sources[left] = right_source;
        sort_sources[right] = left_source;
      }}
      __syncthreads();
    }}
  }}
  #pragma unroll
  for (int half = 0; half < 2; ++half) {{
    const int column = tid + half * 256;
    output_values[(long long)matrix * N + column] = sort_values[column];
    output_order[map_base + column] = sort_sources[column];
  }}
}}

extern "C" __global__ __launch_bounds__(256, 2)
void {APPLY_NAME}(
    float* __restrict__ base_q,
    const float* __restrict__ repaired,
    const int* __restrict__ order,
    const int* __restrict__ slots,
    const int* __restrict__ fallback_flags,
    int row_tiles,
    int batch) {{
  constexpr int N = 512;
  constexpr int R = 96;
  const int program = (int)blockIdx.x;
  const int matrix = program / row_tiles;
  const int tile = program - matrix * row_tiles;
  const int tid = (int)threadIdx.x;
  if (matrix >= batch || fallback_flags[matrix] == 0) return;
  const int rows_per_tile = (N + row_tiles - 1) / row_tiles;
  const int row_begin = tile * rows_per_tile;
  const int row_end = min(N, row_begin + rows_per_tile);
  const long long q_base = (long long)matrix * N * N;
  const long long repair_base = (long long)matrix * N * R;
  const long long map_base = (long long)matrix * N;
  __shared__ float row_buffer[N];
  for (int row = row_begin; row < row_end; ++row) {{
    row_buffer[tid] = base_q[q_base + (long long)row * N + tid];
    row_buffer[tid + 256] =
        base_q[q_base + (long long)row * N + tid + 256];
    __syncthreads();
    #pragma unroll
    for (int half = 0; half < 2; ++half) {{
      const int output_column = tid + half * 256;
      const int source = order[map_base + output_column];
      const int slot = slots[map_base + source];
      base_q[q_base + (long long)row * N + output_column] = slot >= 0
          ? repaired[repair_base + (long long)row * R + slot]
          : row_buffer[source];
    }}
    __syncthreads();
  }}
}}
'''


def digest() -> str:
    # Hash the module actually imported.  This lets the experiment run from
    # the immutable E994 archive while the shared workspace integrates other
    # agents' candidates concurrently.
    return hashlib.sha256(Path(sub.__file__).read_bytes()).hexdigest()


@functools.cache
def kernel():
    return sub.CUDAKernel(sub._fast_nvrtc_compile(SOURCE, NAME), NAME)


@functools.cache
def apply_kernel():
    return sub.CUDAKernel(
        sub._fast_nvrtc_compile(SOURCE, APPLY_NAME), APPLY_NAME
    )


@torch.no_grad()
def candidate(base_q, projected, repaired, indices, local_values):
    global LAST_FLAGS
    batch, n, _ = base_q.shape
    if (
        n != 512
        or projected.shape != base_q.shape
        or repaired.shape != (batch, 512, 96)
        or indices.shape != (batch, 96)
        or local_values.shape != (batch, 96)
    ):
        raise ValueError("E1001a requires fixed n512 rank96 layouts")
    output_values = torch.empty((batch, 512), device=base_q.device)
    order = torch.empty(
        (batch, 512), device=base_q.device, dtype=torch.int32
    )
    slots = torch.empty_like(order)
    flags = torch.empty(
        (batch,), device=base_q.device, dtype=torch.int32
    )
    kernel().launch(
        (batch, 1, 1),
        (256, 1, 1),
        (
            base_q,
            projected,
            repaired,
            indices,
            local_values,
            output_values,
            order,
            slots,
            flags,
            batch,
        ),
    )
    row_tiles = 64
    apply_kernel().launch(
        (batch * row_tiles, 1, 1),
        (256, 1, 1),
        (
            base_q,
            repaired,
            order,
            slots,
            flags,
            row_tiles,
            batch,
        ),
    )
    LAST_FLAGS = flags
    return base_q, output_values


@torch.no_grad()
def capture_then_production(*args):
    global CAPTURED
    CAPTURED = tuple(args)
    return ORIGINAL(*args)


@contextmanager
def patched(function):
    sub._lapack_rr96_rotate_order = function
    try:
        yield
    finally:
        sub._lapack_rr96_rotate_order = ORIGINAL


def matrix_for(rotation: int | None = None) -> torch.Tensor:
    declared = DECLARED if rotation is None else _combine(DECLARED, rotation)
    return generate_input(
        640,
        512,
        0,
        benchmark_input_seed(declared),
        "lapack_dense_even_spectrum",
    )


@torch.no_grad()
def parent(data: torch.Tensor, function):
    with patched(function):
        return sub.custom_kernel(data)


@torch.no_grad()
def structural_diagnostics(captured) -> dict:
    base_q, projected, repaired, indices, local_values = captured
    del base_q, repaired
    batch = projected.shape[0]
    source_values = projected.diagonal(dim1=-2, dim2=-1).clone()
    source_values.scatter_(1, indices, local_values)
    full_values, full_order = source_values.sort(dim=1)
    sorted_indices = indices.sort(dim=1).values
    direct_values = projected.diagonal(dim1=-2, dim2=-1).clone()
    direct_values.scatter_(1, sorted_indices, local_values)
    selected = torch.zeros(
        (batch, 512), device=projected.device, dtype=torch.bool
    )
    selected.scatter_(1, indices, True)
    positions = torch.arange(512, device=projected.device)[None, :]
    moved = (full_order != positions).sum(dim=1)
    unselected_moved = ((full_order != positions) & ~selected).sum(dim=1)
    selected_fixed = ((full_order == positions) & selected).sum(dim=1)
    local_sorted = (local_values[:, :-1] <= local_values[:, 1:]).all(dim=1)
    final_sorted = (direct_values[:, :-1] < direct_values[:, 1:]).all(dim=1)
    return {
        "rows": batch,
        "local_values_sorted_all": bool(local_sorted.all().item()),
        "direct_values_strict_sorted_all": bool(final_sorted.all().item()),
        "direct_values_bitwise_full_sort": bool(
            torch.equal(direct_values, full_values)
        ),
        "unselected_moved_total": int(unselected_moved.sum().item()),
        "unselected_moved_max_per_row": int(unselected_moved.max().item()),
        "moved_columns_min": int(moved.min().item()),
        "moved_columns_median": float(moved.float().median().item()),
        "moved_columns_max": int(moved.max().item()),
        "selected_fixed_fraction": float(
            selected_fixed.sum().item() / (batch * 96)
        ),
    }


def equality(production, trial) -> dict:
    return {
        "q_bitwise": bool(torch.equal(production[0], trial[0])),
        "l_bitwise": bool(torch.equal(production[1], trial[1])),
        "q_max_abs": float((production[0] - trial[0]).abs().amax()),
        "l_max_abs": float((production[1] - trial[1]).abs().amax()),
        "trial_l_sorted": bool(
            (trial[1][:, :-1] <= trial[1][:, 1:]).all().item()
        ),
    }


@torch.no_grad()
def audit_case(data: torch.Tensor, rotation: int | None) -> dict:
    global CAPTURED
    CAPTURED = None
    production_parent = parent(data, capture_then_production)
    if CAPTURED is None:
        raise RuntimeError("rank96 stage was not captured")
    captured = CAPTURED
    diagnostics = structural_diagnostics(captured)

    production_stage = ORIGINAL(*captured)
    candidate_base = captured[0].clone()
    candidate_stage = candidate(candidate_base, *captured[1:])
    torch.cuda.synchronize()
    stage_flags = LAST_FLAGS.detach().cpu()
    stage_equal = equality(production_stage, candidate_stage)
    del production_stage, candidate_stage, candidate_base

    candidate_parent = parent(data, candidate)
    torch.cuda.synchronize()
    parent_flags = LAST_FLAGS.detach().cpu()
    parent_equal = equality(production_parent, candidate_parent)
    checker = (
        list(check_implementation(data, candidate_parent))
        if rotation is None
        else None
    )
    result = {
        "rotation": rotation,
        "structural": diagnostics,
        "stage_equivalence": stage_equal,
        "stage_fallback_rows": int(stage_flags.sum().item()),
        "parent_equivalence": parent_equal,
        "parent_fallback_rows": int(parent_flags.sum().item()),
        "actual_checker": checker,
    }
    result["passed"] = bool(
        all((stage_equal["q_bitwise"], stage_equal["l_bitwise"]))
        and all((parent_equal["q_bitwise"], parent_equal["l_bitwise"]))
        and diagnostics["local_values_sorted_all"]
        # The direct invariant is not universal.  Rows that fail its strict-L
        # predicate are valid only because the same-CTA exact fallback above
        # reproduces production bitwise.  Stage/parent flag parity also checks
        # that the predicate is deterministic in its real parent context.
        and int(stage_flags.sum().item())
        == int(parent_flags.sum().item())
        and (checker is None or checker[0])
    )
    del production_parent, candidate_parent
    CAPTURED = None
    return result


def synchronized_ms(function, setup=None) -> float:
    if setup is not None:
        setup()
    clear_l2_cache()
    torch.cuda.synchronize()
    begin = time.perf_counter_ns()
    output = function()
    torch.cuda.synchronize()
    elapsed = (time.perf_counter_ns() - begin) / 1.0e6
    del output
    return elapsed


def paired(functions, setups, pairs: int, label: str) -> dict:
    for name in ("production", "candidate", "candidate", "production"):
        if setups.get(name) is not None:
            setups[name]()
        output = functions[name]()
        del output
    torch.cuda.synchronize()
    samples = {"production": [], "candidate": []}
    savings = []
    for pair in range(pairs):
        order = ("production", "candidate")
        if pair & 1:
            order = tuple(reversed(order))
        row = {}
        for name in order:
            row[name] = synchronized_ms(functions[name], setups.get(name))
            samples[name].append(row[name])
        savings.append(row["production"] - row["candidate"])
        print(
            f"{label} pair={pair + 1:02d}/{pairs} "
            f"production={row['production']:.6f} "
            f"candidate={row['candidate']:.6f} "
            f"saving={savings[-1]:+.6f}",
            flush=True,
        )
    return {
        "pairs": pairs,
        "production_median_ms": statistics.median(samples["production"]),
        "candidate_median_ms": statistics.median(samples["candidate"]),
        "paired_saving_median_ms": statistics.median(savings),
        "wins": sum(value > 0.0 for value in savings),
        "samples_ms": samples,
        "paired_savings_ms": savings,
    }


def write_result(result) -> None:
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")


@torch.no_grad()
def main() -> None:
    observed = digest()
    if observed != EXPECTED:
        raise RuntimeError(f"submission source drift: {observed}")
    kernel()
    apply_kernel()
    result = {
        "experiment": "E1001a LAPACK rr96 sparse in-place writeback",
        "source_sha256": observed,
        "default_queue_only": True,
        "cuda": {
            "symbol": NAME,
            "common_path": "sort96 targets + strict-L predicate + write96 columns",
            "fallback": "exact full sort + parallel shared-row in-place permutation",
            "host_sync_in_route": False,
            "secondary_streams": False,
        },
        "actual": None,
        "rotations": [],
        "stage_timing": None,
        "parent_timing": None,
        "decision": "RUNNING",
    }

    actual = matrix_for()
    result["actual"] = audit_case(actual, None)
    print("actual", result["actual"], flush=True)
    write_result(result)
    all_safe = result["actual"]["passed"]
    for rotation in ROTATIONS:
        data = matrix_for(rotation)
        row = audit_case(data, rotation)
        result["rotations"].append(row)
        all_safe &= row["passed"]
        print(
            f"rotation={rotation} passed={row['passed']} "
            f"moved={row['structural']['moved_columns_min']}/"
            f"{row['structural']['moved_columns_median']}/"
            f"{row['structural']['moved_columns_max']} "
            f"fallback={row['parent_fallback_rows']}",
            flush=True,
        )
        write_result(result)
        del data
        torch.cuda.empty_cache()
        if not row["passed"]:
            break
    result["all_actual_plus_21_rotations_safe"] = bool(
        all_safe and len(result["rotations"]) == len(ROTATIONS)
    )

    if result["all_actual_plus_21_rotations_safe"]:
        global CAPTURED
        CAPTURED = None
        captured_parent = parent(actual, capture_then_production)
        del captured_parent
        if CAPTURED is None:
            raise RuntimeError("timing capture failed")
        captured = CAPTURED
        pristine = captured[0].clone()
        workspace = pristine.clone()
        result["stage_timing"] = paired(
            {
                "production": lambda: ORIGINAL(*captured),
                "candidate": lambda: candidate(workspace, *captured[1:]),
            },
            {
                "production": None,
                "candidate": lambda: workspace.copy_(pristine),
            },
            24,
            "stage",
        )
        del captured, pristine, workspace
        CAPTURED = None
        torch.cuda.empty_cache()
        result["parent_timing"] = paired(
            {
                "production": lambda: parent(actual, ORIGINAL),
                "candidate": lambda: parent(actual, candidate),
            },
            {"production": None, "candidate": None},
            24,
            "parent",
        )
        timing = result["parent_timing"]
        result["decision"] = (
            "PROMOTE"
            if timing["paired_saving_median_ms"] >= 0.3
            and timing["wins"] >= 18
            else "NO_GO_PARENT"
        )
    else:
        result["decision"] = "NO_GO_INVARIANT"

    result["source_sha256_at_finish"] = digest()
    write_result(result)
    print("decision", result["decision"], "output", OUTPUT, flush=True)


if __name__ == "__main__":
    main()
