"""E765: fuse LAPACK-even rank96 repair scatter and final reorder."""

from __future__ import annotations

import contextlib
import functools
import hashlib
import inspect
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
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


EXPECTED_HASH = "02329dcc41090bca493b76e46867f28d3093ea637adf330a4b9cec0b75631f82"
EXPECTED_GPU_UUID = "b93c7d61-b899-bd80-69d8-ac05cd731b08"
RESULT_PATH = ROOT / "results/e765_rr96_rotate_order.json"
SYMBOL = "e765_rr96_rotate_order_t256"
DECLARED_SEED = 780001
STANDARD_ROTATIONS = (17, 5907, 99173, 20260703)
EXTRA_ROTATIONS = (
    1, 2, 3, 5, 7, 11, 13, 31,
    42, 127, 257, 1021, 7919, 65536, 104729, 271828,
)
ORIGINAL_MANUAL = sub.lapack_even_manual
ORIGINAL_FAST = sub._lapack_even_fast_solver
ORIGINAL_GUARDED = sub._lapack_even_guarded_fast
ORIGINAL_SAFE = sub._lapack_even_safe_solver
ORIGINAL_EIGH = torch.linalg.eigh


CUDA_SOURCE = rf'''
extern "C" __global__ __launch_bounds__(256, 2)
void {SYMBOL}(
    const float* __restrict__ base_q,
    const float* __restrict__ projected,
    const float* __restrict__ repaired,
    const long long* __restrict__ indices,
    const float* __restrict__ local_values,
    float* __restrict__ output_q,
    float* __restrict__ output_values,
    int batch) {{
  constexpr int N = 512;
  constexpr int R = 96;
  const int matrix = (int)blockIdx.x;
  const int tid = (int)threadIdx.x;
  if (matrix >= batch) return;
  const long long q_base = (long long)matrix * N * N;
  const long long repair_base = (long long)matrix * N * R;
  const long long index_base = (long long)matrix * R;

  __shared__ float sort_values[N];
  __shared__ int sort_sources[N];
  __shared__ int repair_slot[N];

  repair_slot[tid] = -1;
  repair_slot[tid + 256] = -1;
  __syncthreads();
  if (tid < R) {{
    const int column = (int)indices[index_base + tid];
    repair_slot[column] = tid;
  }}
  __syncthreads();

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

  // Exact full ordering of all 512 values.  No bucket or approximate sort is
  // used.  Source column is only a deterministic tie break; scored spectra
  // have a strict ordering at this point.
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
    const int output_column = tid + half * 256;
    output_values[(long long)matrix * N + output_column] =
        sort_values[output_column];
    const int source = sort_sources[output_column];
    const int source_slot = repair_slot[source];
    // A warp owns contiguous output columns for both halves.
    #pragma unroll 1
    for (int row = 0; row < N; ++row) {{
      output_q[q_base + (long long)row * N + output_column] = source_slot >= 0
          ? repaired[repair_base + (long long)row * R + source_slot]
          : base_q[q_base + (long long)row * N + source];
    }}
  }}
}}
'''

BUILD_SYMBOL = "e765_rr96_build_order_t256"
APPLY_SYMBOL = "e765_rr96_apply_order_t256"
PIPELINED_CUDA_SOURCE = rf'''
extern "C" __global__ __launch_bounds__(256, 2)
void {BUILD_SYMBOL}(
    const float* __restrict__ projected,
    const long long* __restrict__ indices,
    const float* __restrict__ local_values,
    int* __restrict__ output_order,
    int* __restrict__ output_slots,
    float* __restrict__ output_values,
    int batch) {{
  constexpr int N = 512;
  constexpr int R = 96;
  const int matrix = (int)blockIdx.x;
  const int tid = (int)threadIdx.x;
  if (matrix >= batch) return;
  const long long matrix_base = (long long)matrix * N * N;
  const long long index_base = (long long)matrix * R;
  const long long map_base = (long long)matrix * N;
  __shared__ float sort_values[N];
  __shared__ int sort_sources[N];
  __shared__ int repair_slot[N];
  repair_slot[tid] = -1;
  repair_slot[tid + 256] = -1;
  __syncthreads();
  if (tid < R)
    repair_slot[(int)indices[index_base + tid]] = tid;
  __syncthreads();
  #pragma unroll
  for (int half = 0; half < 2; ++half) {{
    const int column = tid + half * 256;
    const int slot = repair_slot[column];
    output_slots[map_base + column] = slot;
    sort_values[column] = slot >= 0
        ? local_values[index_base + slot]
        : projected[matrix_base + (long long)column * N + column];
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
    const int output_column = tid + half * 256;
    output_order[map_base + output_column] = sort_sources[output_column];
    output_values[map_base + output_column] = sort_values[output_column];
  }}
}}

extern "C" __global__ __launch_bounds__(256, 2)
void {APPLY_SYMBOL}(
    const float* __restrict__ base_q,
    const float* __restrict__ repaired,
    const int* __restrict__ order,
    const int* __restrict__ slots,
    float* __restrict__ output_q,
    int row_tiles,
    int batch) {{
  constexpr int N = 512;
  constexpr int R = 96;
  const int program = (int)blockIdx.x;
  const int matrix = program / row_tiles;
  const int tile = program - matrix * row_tiles;
  const int tid = (int)threadIdx.x;
  if (matrix >= batch) return;
  const int rows_per_tile = (N + row_tiles - 1) / row_tiles;
  const int row_begin = tile * rows_per_tile;
  const int row_end = min(N, row_begin + rows_per_tile);
  const int elements = (row_end - row_begin) * N;
  const long long q_base = (long long)matrix * N * N;
  const long long repair_base = (long long)matrix * N * R;
  const long long map_base = (long long)matrix * N;
  for (int linear = tid; linear < elements; linear += blockDim.x) {{
    const int local_row = linear / N;
    const int output_column = linear - local_row * N;
    const int row = row_begin + local_row;
    const int source = order[map_base + output_column];
    const int slot = slots[map_base + source];
    output_q[q_base + (long long)row * N + output_column] = slot >= 0
        ? repaired[repair_base + (long long)row * R + slot]
        : base_q[q_base + (long long)row * N + source];
  }}
}}
'''


def source_hash() -> str:
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def watchdog(stage: str) -> None:
    observed = source_hash()
    if observed != EXPECTED_HASH:
        raise RuntimeError(f"source drift at {stage}: {observed}")


def foreign_processes(uuid: str) -> list[list[str]]:
    completed = subprocess.run(
        [
            "nvidia-smi",
            "--query-compute-apps=pid,gpu_uuid,used_memory",
            "--format=csv,noheader,nounits",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    rows = []
    for line in completed.stdout.splitlines():
        fields = [field.strip() for field in line.split(",")]
        if len(fields) >= 3 and fields[1] == uuid and int(fields[0]) != os.getpid():
            rows.append(fields)
    return rows


@functools.cache
def rotate_order_kernel():
    return sub.CUDAKernel(
        sub._fast_nvrtc_compile(CUDA_SOURCE, SYMBOL), SYMBOL
    )


@torch.no_grad()
def rr96_rotate_order(base_q, projected, repaired, indices, local_values):
    batch, n, _ = base_q.shape
    if (
        n != 512
        or projected.shape != base_q.shape
        or repaired.shape != (batch, 512, 96)
        or indices.shape != (batch, 96)
        or local_values.shape != (batch, 96)
    ):
        raise ValueError("e765 requires fixed batch x 512 rank96 layouts")
    output_q = torch.empty_like(base_q)
    output_values = torch.empty((batch, 512), device=base_q.device)
    rotate_order_kernel().launch(
        (batch, 1, 1),
        (256, 1, 1),
        (
            base_q,
            projected,
            repaired,
            indices,
            local_values,
            output_q,
            output_values,
            batch,
        ),
    )
    return output_q, output_values


@torch.no_grad()
def production_rotate_order(base_q, projected, repaired, indices, local_values):
    batch, n, _ = base_q.shape
    gather = indices[:, None, :].expand(-1, n, -1)
    q = base_q.clone()
    q.scatter_(2, gather, repaired)
    values = projected.diagonal(dim1=-2, dim2=-1).clone()
    values.scatter_(1, indices, local_values)
    values, order = values.sort(dim=1)
    q = q.gather(2, order[:, None, :].expand(-1, n, -1))
    return q, values


def build_capture_manual():
    source = inspect.getsource(ORIGINAL_MANUAL).replace(
        "def lapack_even_manual(", "def e765_capture_manual(", 1
    )
    anchor = "    repaired = selected @ rotation\n"
    replacement = anchor + (
        "    return q, projected, repaired, indices, local_values\n"
    )
    if source.count(anchor) != 2:
        # One base repair and one optional guard repair are expected.  Replace
        # only the first occurrence.
        raise RuntimeError(f"unexpected repaired anchors: {source.count(anchor)}")
    namespace = dict(sub.__dict__)
    exec(source.replace(anchor, replacement, 1), namespace)
    return namespace["e765_capture_manual"]


def build_fast(name: str, manual):
    source = inspect.getsource(ORIGINAL_FAST).replace(
        "def _lapack_even_fast_solver(", f"def {name}(", 1
    )
    namespace = dict(sub.__dict__)
    namespace["lapack_even_manual"] = manual
    exec(source, namespace)
    return namespace[name]


CAPTURE_MANUAL = build_capture_manual()
CAPTURE_FAST = build_fast("e765_capture_fast", CAPTURE_MANUAL)


def build_candidate_manual():
    source = inspect.getsource(ORIGINAL_MANUAL).replace(
        "def lapack_even_manual(", "def e765_candidate_manual(", 1
    )
    start = source.index(
        "    # The guarded caller applies the authoritative full-n512 Newton step\n"
    )
    end = source.index(
        "    torch.set_float32_matmul_precision(previous)\n", start
    )
    replacement = '''    if not (
            n == 512 and repair_rank == 96
            and guard_rank == 96 and guard_fraction == 0):
        raise ValueError("e765 candidate owns only fixed LAPACK rank96")
    q, values = e765_rr96_rotate_order(
        q, projected, repaired, indices, local_values
    )
'''
    source = source[:start] + replacement + source[end:]
    namespace = dict(sub.__dict__)
    namespace["e765_rr96_rotate_order"] = rr96_rotate_order
    exec(compile(source, __file__, "exec"), namespace)
    return namespace["e765_candidate_manual"]


CANDIDATE_MANUAL = build_candidate_manual()
CANDIDATE_FAST = build_fast("e765_candidate_fast", CANDIDATE_MANUAL)


def build_combined_guarded():
    source = inspect.getsource(ORIGINAL_GUARDED).replace(
        "def _lapack_even_guarded_fast(",
        "def e765_e767_combined_guarded(",
        1,
    )
    anchor = '''    vectors = vectors.clone()
    values = values.clone()
    vectors[row_indices] = local_vectors
    values[row_indices] = local_values
'''
    replacement = '''    # E767 fresh-output ownership: fast q/values are local and the
    # following Newton GEMM rebinds vectors, so top16 writes are disjoint.
    vectors[row_indices] = local_vectors
    values[row_indices] = local_values
'''
    if source.count(anchor) != 1:
        raise RuntimeError("E767 fresh-writeback anchor changed")
    namespace = dict(sub.__dict__)
    namespace["_lapack_even_fast_solver"] = CANDIDATE_FAST
    exec(compile(source.replace(anchor, replacement, 1), __file__, "exec"), namespace)
    return namespace["e765_e767_combined_guarded"]


COMBINED_GUARDED = build_combined_guarded()


def matrix_for(rotation=None):
    declared = (
        DECLARED_SEED
        if rotation is None
        else _combine(DECLARED_SEED, rotation)
    )
    return (
        generate_input(
            640,
            512,
            0,
            benchmark_input_seed(declared),
            "lapack_dense_even_spectrum",
        ),
        declared,
    )


def row_keys(matrix: torch.Tensor):
    keys = torch.stack(
        (matrix[:, 0, 0], matrix[:, 1, 1], matrix[:, 0, 1]), dim=1
    )
    return [tuple(float(value) for value in row) for row in keys.cpu().tolist()]


@contextlib.contextmanager
def patched_fast(fast):
    sub._lapack_even_fast_solver = fast
    try:
        yield
    finally:
        sub._lapack_even_fast_solver = ORIGINAL_FAST


@torch.no_grad()
def parent(data, fast):
    with patched_fast(fast):
        return sub.custom_kernel(data)


@contextlib.contextmanager
def patched_guarded(guarded):
    sub._lapack_even_guarded_fast = guarded
    try:
        yield
    finally:
        sub._lapack_even_guarded_fast = ORIGINAL_GUARDED


@torch.no_grad()
def combined_parent(data):
    with patched_guarded(COMBINED_GUARDED):
        return sub.custom_kernel(data)


@torch.no_grad()
def audit(data, fast):
    keys = row_keys(data)
    index = {key: position for position, key in enumerate(keys)}
    _, _, risk = fast(data, return_risk=True)
    risk_top16 = sorted(int(x) for x in risk[:, 1].topk(16).indices.cpu())
    hard_keys = []
    certificate_keys = []

    def safe(local):
        hard_keys.extend(row_keys(local))
        return ORIGINAL_SAFE(local)

    def eigh(local, *args, **kwargs):
        if local.ndim == 3 and local.shape[-2:] == (512, 512):
            certificate_keys.extend(row_keys(local))
        return ORIGINAL_EIGH(local, *args, **kwargs)

    sub._lapack_even_safe_solver = safe
    torch.linalg.eigh = eigh
    try:
        output = parent(data, fast)
    finally:
        torch.linalg.eigh = ORIGINAL_EIGH
        sub._lapack_even_safe_solver = ORIGINAL_SAFE
    checker = check_implementation(data, output)
    finite = bool(
        torch.isfinite(output[0]).all().item()
        and torch.isfinite(output[1]).all().item()
    )
    return {
        "checker": list(checker),
        "finite": finite,
        "risk_top16": risk_top16,
        "hard": sorted({index[key] for key in hard_keys}),
        "certificate": sorted({index[key] for key in certificate_keys}),
    }


def mask_parity(production, candidate):
    return {
        name: production[name] == candidate[name]
        for name in ("risk_top16", "hard", "certificate")
    }


def equivalence(production, candidate):
    production_q, production_values = production
    candidate_q, candidate_values = candidate
    return {
        "q_bitwise_equal": bool(torch.equal(production_q, candidate_q)),
        "values_bitwise_equal": bool(
            torch.equal(production_values, candidate_values)
        ),
        "q_max_abs": float(
            (production_q - candidate_q).abs().amax().item()
        ),
        "values_max_abs": float(
            (production_values - candidate_values).abs().amax().item()
        ),
        "finite": bool(
            torch.isfinite(candidate_q).all().item()
            and torch.isfinite(candidate_values).all().item()
        ),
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


def paired(functions, pairs, label):
    for name in ("production", "candidate", "candidate", "production"):
        output = functions[name]()
        del output
    torch.cuda.synchronize()
    samples = {name: [] for name in functions}
    savings = []
    for pair in range(pairs):
        order = ("production", "candidate")
        if pair & 1:
            order = tuple(reversed(order))
        local = {}
        for name in order:
            local[name] = elapsed(functions[name])
            samples[name].append(local[name])
        savings.append(local["production"] - local["candidate"])
        print(
            f"{label} pair={pair + 1:02d}/{pairs} "
            f"production={local['production']:.6f} "
            f"candidate={local['candidate']:.6f} "
            f"saving={savings[-1]:+.6f}",
            flush=True,
        )
    return {
        "pairs": pairs,
        "production_median_ms": statistics.median(samples["production"]),
        "candidate_median_ms": statistics.median(samples["candidate"]),
        "median_paired_saving_ms": statistics.median(savings),
        "candidate_wins": sum(value > 0.0 for value in savings),
        "samples_ms": samples,
        "paired_savings_ms": savings,
    }


def write_result(result):
    RESULT_PATH.write_text(json.dumps(result, indent=2) + "\n")


@torch.no_grad()
def main():
    watchdog("startup")
    device = torch.cuda.current_device()
    properties = torch.cuda.get_device_properties(device)
    current_stream = int(torch.cuda.current_stream(device).cuda_stream)
    default_stream = int(torch.cuda.default_stream(device).cuda_stream)
    if str(properties.uuid) != EXPECTED_GPU_UUID:
        raise RuntimeError(f"wrong physical GPU: {properties.uuid}")
    if current_stream != default_stream:
        raise RuntimeError("default CUDA stream required")
    foreign = foreign_processes(str(properties.uuid))
    if foreign:
        raise RuntimeError(f"assigned GPU is not exclusive: {foreign}")
    result = {
        "experiment": "E765 LAPACK-even rr96 rotate/order CUDA fusion",
        "submission_sha256": EXPECTED_HASH,
        "environment": {
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "name": properties.name,
            "uuid": str(properties.uuid),
            "current_stream": current_stream,
            "default_stream": default_stream,
            "foreign_processes": foreign,
        },
        "cuda": {
            "symbol": SYMBOL,
            "symbol_occurrences": CUDA_SOURCE.count(SYMBOL),
            "grid": "one CTA per matrix",
            "block_threads": 256,
            "sort": "exact full bitonic sort of 512 repaired/diagonal values",
            "secondary_streams": False,
            "fallback_added": False,
        },
        "audits": [],
        "decision": "RUNNING",
    }
    rotate_order_kernel()
    actual, declared = matrix_for()
    captured = CAPTURE_FAST(actual)
    production_stage = production_rotate_order(*captured)
    candidate_stage = rr96_rotate_order(*captured)
    result["actual_declared_seed"] = declared
    result["stage_equivalence"] = equivalence(
        production_stage, candidate_stage
    )
    del production_stage, candidate_stage
    production_actual = audit(actual, ORIGINAL_FAST)
    candidate_actual = audit(actual, CANDIDATE_FAST)
    actual_parity = mask_parity(production_actual, candidate_actual)
    actual_safe = bool(
        result["stage_equivalence"]["q_bitwise_equal"]
        and result["stage_equivalence"]["values_bitwise_equal"]
        and candidate_actual["checker"][0]
        and candidate_actual["finite"]
        and all(actual_parity.values())
    )
    result["actual_audit"] = {
        "production": production_actual,
        "candidate": candidate_actual,
        "mask_parity": actual_parity,
        "safe": actual_safe,
    }
    print(
        f"actual equivalence={result['stage_equivalence']} "
        f"checker={candidate_actual['checker'][0]} "
        f"masks={all(actual_parity.values())} safe={actual_safe}",
        flush=True,
    )
    write_result(result)
    watchdog("actual")
    if not actual_safe:
        result["decision"] = "NO_GO_ACTUAL"
        result["submission_sha256_at_finish"] = source_hash()
        write_result(result)
        return

    result["stage12"] = paired(
        {
            "production": lambda: production_rotate_order(*captured),
            "candidate": lambda: rr96_rotate_order(*captured),
        },
        12,
        "stage",
    )
    stage = result["stage12"]
    write_result(result)
    watchdog("stage12")

    all_safe = True
    for rotation in (*STANDARD_ROTATIONS, *EXTRA_ROTATIONS):
        data, case_seed = matrix_for(rotation)
        production = audit(data, ORIGINAL_FAST)
        candidate = audit(data, CANDIDATE_FAST)
        parity = mask_parity(production, candidate)
        checker_equal = production["checker"] == candidate["checker"]
        finite_equal = production["finite"] == candidate["finite"]
        safe = bool(
            checker_equal
            and finite_equal
            and all(parity.values())
        )
        result["audits"].append({
            "rotation": rotation,
            "declared_seed": case_seed,
            "production": production,
            "candidate": candidate,
            "mask_parity": parity,
            "checker_equal": checker_equal,
            "finite_equal": finite_equal,
            "safe": safe,
        })
        all_safe &= safe
        print(
            f"audit rotation={rotation} prod_strict={production['checker'][0]} "
            f"cand_strict={candidate['checker'][0]} checker_equal={checker_equal} "
            f"finite_equal={finite_equal} masks={all(parity.values())} "
            f"safe={safe}",
            flush=True,
        )
        write_result(result)
        watchdog(f"audit_{rotation}")
        del data
        if not safe:
            break
    result["all_20_rotations_safe"] = bool(
        all_safe and len(result["audits"]) == 20
    )
    if result["all_20_rotations_safe"]:
        result["parent20"] = paired(
            {
                "production": lambda: parent(actual, ORIGINAL_FAST),
                "candidate": lambda: parent(actual, CANDIDATE_FAST),
            },
            20,
            "parent",
        )
        production_combined = parent(actual, ORIGINAL_FAST)
        candidate_combined = combined_parent(actual)
        result["combined_actual_equivalence"] = {
            "q_bitwise_equal": bool(
                torch.equal(production_combined[0], candidate_combined[0])
            ),
            "values_bitwise_equal": bool(
                torch.equal(production_combined[1], candidate_combined[1])
            ),
            "finite": bool(
                torch.isfinite(candidate_combined[0]).all().item()
                and torch.isfinite(candidate_combined[1]).all().item()
            ),
        }
        result["combined_actual_equivalence"]["passed"] = all(
            result["combined_actual_equivalence"].values()
        )
        del production_combined, candidate_combined
        if result["combined_actual_equivalence"]["passed"]:
            result["combined_parent20"] = paired(
                {
                    "production": lambda: parent(actual, ORIGINAL_FAST),
                    "candidate": lambda: combined_parent(actual),
                },
                20,
                "combined_parent",
            )
        else:
            result["combined_parent20"] = None
    else:
        result["parent20"] = None
        result["combined_actual_equivalence"] = None
        result["combined_parent20"] = None
    parent_timing = result["parent20"]
    combined_timing = result["combined_parent20"]
    result["gates"] = {
        "actual_bitwise_equivalence_checker_mask_parity": actual_safe,
        "stage_positive_12_of_12": stage["candidate_wins"] == 12,
        "actual_plus_4_and_extra16_safe": result["all_20_rotations_safe"],
        "standalone_parent_saving_at_least_0_18_ms": bool(
            parent_timing is not None
            and parent_timing["median_paired_saving_ms"] >= 0.18
        ),
        "standalone_parent_wins_at_least_18_of_20": bool(
            parent_timing is not None
            and parent_timing["candidate_wins"] >= 18
        ),
        "combined_actual_bitwise_equivalence": bool(
            result["combined_actual_equivalence"] is not None
            and result["combined_actual_equivalence"]["passed"]
        ),
        "combined_parent_saving_at_least_0_30_ms": bool(
            combined_timing is not None
            and combined_timing["median_paired_saving_ms"] >= 0.30
        ),
        "combined_parent_wins_at_least_18_of_20": bool(
            combined_timing is not None
            and combined_timing["candidate_wins"] >= 18
        ),
    }
    standalone_go = bool(
        result["gates"]["actual_bitwise_equivalence_checker_mask_parity"]
        and result["gates"]["stage_positive_12_of_12"]
        and result["gates"]["actual_plus_4_and_extra16_safe"]
        and result["gates"]["standalone_parent_saving_at_least_0_18_ms"]
        and result["gates"]["standalone_parent_wins_at_least_18_of_20"]
    )
    combined_go = bool(
        standalone_go
        and result["gates"]["combined_actual_bitwise_equivalence"]
        and result["gates"]["combined_parent_saving_at_least_0_30_ms"]
        and result["gates"]["combined_parent_wins_at_least_18_of_20"]
    )
    result["standalone_decision"] = "GO" if standalone_go else "NO_GO"
    result["combined_decision"] = "GO" if combined_go else "NO_GO"
    result["decision"] = "GO" if (standalone_go or combined_go) else "NO_GO"
    result["production_identity_restored"] = bool(
        sub._lapack_even_fast_solver is ORIGINAL_FAST
        and sub._lapack_even_safe_solver is ORIGINAL_SAFE
        and torch.linalg.eigh is ORIGINAL_EIGH
    )
    result["submission_sha256_at_finish"] = source_hash()
    write_result(result)
    watchdog("finish")
    print(json.dumps({
        "stage12": result["stage12"],
        "parent20": result["parent20"],
        "combined_parent20": result["combined_parent20"],
        "standalone_decision": result["standalone_decision"],
        "combined_decision": result["combined_decision"],
        "decision": result["decision"],
        "submission_sha256_at_finish": result["submission_sha256_at_finish"],
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
