"""B200 persistent shared-Q prototype for E549 dense panel replay.

One CUDA CTA owns one ``matrix x 32 output columns`` tile.  It loads the full
1024x32 Q tile into 128 KiB of shared memory, applies a selected sequence of
compact-WY panels serially, and stores Q once.  Projection and transformed
scratch add 8 KiB.  The prototype first compares two eight-panel slices with
the production Triton kernel; only a credible roofline permits the full
31-panel experiment.

Research only.  No production source or auxiliary stream is used.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import statistics
import sys

import torch
import triton


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import submission as sub
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


EXPECTED_HASH = "b1430d2f008f87e4001a207d3de4674ab648c4580322708f0cb6e62a735900fb"
EXPECTED_GPU_UUID = "98a64eff-8576-c204-4c2a-bd1ded23cc72"
DECLARED_SEED = 770002
ROTATIONS = (17, 5907, 99173, 20260703)
N = 1024
COLS = 32
Q_FLOATS = N * COLS
SCRATCH_FLOATS = 2 * COLS * COLS
SHARED_BYTES = (Q_FLOATS + SCRATCH_FLOATS) * 4
BLOCK_THREADS = int(os.environ.get("B200_PERSISTENT_THREADS", "256"))
if BLOCK_THREADS not in (256, 512, 1024):
    raise ValueError("B200_PERSISTENT_THREADS must be 256, 512, or 1024")
ORIGINAL_BACKTRANSFORM = sub.dense_panel_backtransform


def source_hash():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def assert_hash(stage):
    observed = source_hash()
    if observed != EXPECTED_HASH:
        raise RuntimeError(
            f"source drift at {stage}: expected {EXPECTED_HASH}, got {observed}"
        )


def environment_audit():
    assert_hash("environment")
    device = torch.cuda.current_device()
    props = torch.cuda.get_device_properties(device)
    uuid = str(props.uuid)
    if uuid != EXPECTED_GPU_UUID:
        raise RuntimeError(f"wrong physical GPU: {uuid}")
    current = int(torch.cuda.current_stream(device).cuda_stream)
    default = int(torch.cuda.default_stream(device).cuda_stream)
    if current != default:
        raise RuntimeError(f"non-default CUDA stream: {current} != {default}")
    return {
        "logical_index": device,
        "name": props.name,
        "uuid": uuid,
        "current_stream": current,
        "default_stream": default,
        "default_stream_verified": True,
        "shared_memory_per_sm": int(props.shared_memory_per_multiprocessor),
        "shared_memory_per_block_optin": int(props.shared_memory_per_block_optin),
        "prototype_dynamic_shared_bytes": SHARED_BYTES,
        "shared_memory_cta_limit_per_sm": int(
            props.shared_memory_per_multiprocessor // SHARED_BYTES
        ),
        "sm_count": int(props.multi_processor_count),
    }


def matrix_for(declared_seed):
    return generate_input(
        60,
        1024,
        2,
        benchmark_input_seed(declared_seed),
        "mixed",
    )


@contextmanager
def capture_backtransform(captured):
    def wrapper(q, panels, *, precision="high"):
        if q.shape == (20, 1024, 1024) and len(panels) == 31:
            captured["q"] = q.detach().clone()
            captured["panels"] = [
                (active, panel.detach(), triangular.detach())
                for active, panel, triangular in panels
            ]
        return ORIGINAL_BACKTRANSFORM(q, panels, precision=precision)

    sub.dense_panel_backtransform = wrapper
    try:
        yield
    finally:
        sub.dense_panel_backtransform = ORIGINAL_BACKTRANSFORM


@torch.no_grad()
def capture_actual():
    data = matrix_for(DECLARED_SEED)
    captured = {}
    with capture_backtransform(captured):
        output = sub.custom_kernel(data)
    torch.cuda.synchronize()
    checker = check_implementation(data, output)
    del output
    if "q" not in captured:
        raise RuntimeError("did not capture E549 dense20 panel backtransform")
    assert_hash("after_capture")
    return data, captured["q"], captured["panels"], checker


def _kernel_source(name: str, rows: list[int]) -> str:
    parameters = ["const float* input", "float* output"]
    calls = []
    for index, panel_rows in enumerate(rows):
        parameters.extend(
            [f"const float* panel{index}", f"const float* triangular{index}"]
        )
        calls.append(
            f"  apply_panel<{panel_rows}>(q, projection, transformed, "
            f"panel{index}, triangular{index}, batch);"
        )
    return r'''
#include <cuda_runtime.h>

constexpr int N = 1024;
constexpr int COLS = 32;

template<int ROWS>
__device__ __forceinline__
void apply_panel(float* q, float* projection, float* transformed,
                 const float* panel, const float* triangular, int batch) {
  constexpr int ACTIVE_START = N - ROWS;
  const int tid = threadIdx.x;
  const long long panel_base = (long long)batch * ROWS * COLS;
  const long long triangular_base = (long long)batch * COLS * COLS;

  // Each warp owns one reflector rank and all 32 output columns at a time.
  // The row reduction order is deliberately scalar and increasing.
  for (int element = tid; element < COLS * COLS; element += blockDim.x) {
    const int rank = element >> 5;
    const int column = element & 31;
    float sum = 0.0f;
    #pragma unroll 1
    for (int row = 0; row < ROWS; ++row) {
      sum = __fmaf_rn(
          panel[panel_base + (long long)rank * ROWS + row],
          q[(ACTIVE_START + row) * COLS + column], sum);
    }
    projection[element] = sum;
  }
  __syncthreads();

  // transformed = T^T * projection.  The physical triangular array is T;
  // triangular[k,i] is therefore T^T[i,k].
  for (int element = tid; element < COLS * COLS; element += blockDim.x) {
    const int output_rank = element >> 5;
    const int column = element & 31;
    float sum = 0.0f;
    #pragma unroll 1
    for (int k = 0; k < COLS; ++k) {
      sum = __fmaf_rn(
          triangular[triangular_base + k * COLS + output_rank],
          projection[k * COLS + column], sum);
    }
    transformed[element] = sum;
  }
  __syncthreads();

  // Q -= V * transformed.  Q remains shared-resident for the next panel.
  for (int element = tid; element < ROWS * COLS; element += blockDim.x) {
    const int row = element >> 5;
    const int column = element & 31;
    float sum = 0.0f;
    #pragma unroll 1
    for (int rank = 0; rank < COLS; ++rank) {
      sum = __fmaf_rn(
          panel[panel_base + (long long)rank * ROWS + row],
          transformed[rank * COLS + column], sum);
    }
    const int q_index = (ACTIVE_START + row) * COLS + column;
    q[q_index] = __fsub_rn(q[q_index], sum);
  }
  __syncthreads();
}

extern "C" __global__ __launch_bounds__(''' + str(BLOCK_THREADS) + r''', 1)
void ''' + name + "(" + ", ".join(parameters) + r''') {
  extern __shared__ float storage[];
  float* q = storage;
  float* projection = q + N * COLS;
  float* transformed = projection + COLS * COLS;
  const int batch = blockIdx.x >> 5;
  const int column_tile = blockIdx.x & 31;
  const int first_column = column_tile * COLS;
  const long long input_base = (long long)batch * N * N;

  for (int element = threadIdx.x; element < N * COLS;
       element += blockDim.x) {
    const int row = element >> 5;
    const int column = element & 31;
    q[element] = input[input_base + (long long)row * N
                       + first_column + column];
  }
  __syncthreads();
''' + "\n".join(calls) + r'''
  for (int element = threadIdx.x; element < N * COLS;
       element += blockDim.x) {
    const int row = element >> 5;
    const int column = element & 31;
    output[input_base + (long long)row * N + first_column + column]
        = q[element];
  }
}
'''


_KERNEL_CACHE = {}


def persistent_kernel(selection):
    rows = tuple(int(item[1].shape[1]) for item in selection)
    cached = _KERNEL_CACHE.get(rows)
    if cached is not None:
        return cached
    tag = "_".join(str(row) for row in rows)
    name = (
        f"research_b200_dense_panel_shared_q_t{BLOCK_THREADS}_{len(rows)}_"
        f"{hashlib.sha1(tag.encode()).hexdigest()[:10]}"
    )
    source = _kernel_source(name, list(rows))
    kernel = sub.CUDAKernel(sub._fast_nvrtc_compile(source, name), name)
    _KERNEL_CACHE[rows] = kernel
    return kernel


@torch.no_grad()
def persistent_apply(q, selection):
    output = torch.empty_like(q)
    args = [q, output]
    for _, panel, triangular in selection:
        args.extend((panel, triangular))
    persistent_kernel(selection).launch(
        grid=(q.shape[0] * 32, 1, 1),
        block=(BLOCK_THREADS, 1, 1),
        shared_mem=SHARED_BYTES,
        args=tuple(args),
    )
    return output


@torch.no_grad()
def production_apply(q, selection):
    output = q.clone()
    for active_start, panel, triangular in selection:
        panel_rows = N - active_start
        sub._compact_wy_backtransform_kernel[(q.shape[0], 32)](
            output,
            panel,
            triangular,
            N,
            active_start,
            panel_rows,
            panel_rows * 32,
            0,
            panel_rows,
            32,
            0,
            32 * 32,
            0,
            panel_width=32,
            masked_support=False,
            projection_stages=2,
            block_rows=32,
            block_cols=32,
            use_tf32=False,
            num_warps=4,
            num_stages=2,
        )
    return output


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


def paired_timing(production, candidate, pairs, label):
    for function in (production, candidate, candidate, production):
        output = function()
        del output
    torch.cuda.synchronize()
    samples = {"production": [], "candidate": []}
    savings = []
    for pair in range(pairs):
        order = (
            (("production", production), ("candidate", candidate))
            if pair % 2 == 0
            else (("candidate", candidate), ("production", production))
        )
        local = {}
        for name, function in order:
            local[name] = elapsed(function)
            samples[name].append(local[name])
        savings.append(local["production"] - local["candidate"])
        print(
            f"{label} pair={pair + 1:02d}/{pairs} "
            f"production={local['production']:.6f} "
            f"candidate={local['candidate']:.6f} "
            f"saving={savings[-1]:+.6f}",
            flush=True,
        )
    production_median = statistics.median(samples["production"])
    candidate_median = statistics.median(samples["candidate"])
    paired_saving = statistics.median(savings)
    return {
        "pairs": pairs,
        "production_median_ms": production_median,
        "candidate_median_ms": candidate_median,
        "median_paired_saving_ms": paired_saving,
        "candidate_faster_pairs": sum(value > 0.0 for value in savings),
        "samples_ms": samples,
        "paired_savings_ms": savings,
    }


@torch.no_grad()
def numerical_comparison(q, selection):
    production = production_apply(q, selection)
    candidate = persistent_apply(q, selection)
    torch.cuda.synchronize()
    difference = (candidate - production).abs()
    result = {
        "finite": bool(torch.isfinite(candidate).all().item()),
        "bitwise_equal": bool(torch.equal(candidate, production)),
        "max_abs_difference": float(difference.amax().item()),
        "mean_abs_difference": float(difference.mean().item()),
        "candidate_abs_max": float(candidate.abs().amax().item()),
    }
    del production, candidate, difference
    return result


def selection_info(selection):
    rows = [int(item[1].shape[1]) for item in selection]
    return {
        "panel_count": len(selection),
        "active_starts": [int(item[0]) for item in selection],
        "panel_rows": rows,
        "sum_panel_rows": sum(rows),
        "grid_ctas": 20 * 32,
        "shared_bytes_per_cta": SHARED_BYTES,
        "threads_per_cta": BLOCK_THREADS,
        "logical_q_global_bytes": 20 * N * N * 4 * 2,
        "mathematical_flops": int(
            20
            * 32
            * sum(4 * COLS * COLS * rows_i for rows_i in rows)
            + 20 * 32 * len(rows) * 2 * COLS**3
        ),
    }


def linear_full_prediction(head, tail, full_rows, full_panels):
    # The two eight-panel slices have equal panel/barrier counts, so their
    # timing delta estimates the row-dependent projection/update slope.
    head_rows = head["selection"]["sum_panel_rows"]
    tail_rows = tail["selection"]["sum_panel_rows"]
    head_ms = head["timing"]["candidate_median_ms"]
    tail_ms = tail["timing"]["candidate_median_ms"]
    slope = (tail_ms - head_ms) / (tail_rows - head_rows)
    fixed_eight = head_ms - slope * head_rows
    # Conservatively scale the eight-panel constant with panel count; the Q
    # load/store component is actually paid once, so this overpredicts.
    predicted = slope * full_rows + fixed_eight * (full_panels / 8.0)
    return {
        "row_slope_ms": slope,
        "fixed_eight_panel_ms": fixed_eight,
        "conservative_full31_ms": predicted,
        "assumption": "scale the fitted eight-panel constant by 31/8 despite one-time Q load/store",
    }


@contextmanager
def patched_full_backtransform():
    def candidate(q, panels, *, precision="high"):
        if q.shape == (20, 1024, 1024) and len(panels) == 31 and precision == "highest":
            return persistent_apply(q, list(reversed(panels)))
        return ORIGINAL_BACKTRANSFORM(q, panels, precision=precision)

    sub.dense_panel_backtransform = candidate
    try:
        yield
    finally:
        sub.dense_panel_backtransform = ORIGINAL_BACKTRANSFORM


@torch.no_grad()
def parent(data, candidate):
    if not candidate:
        return sub.custom_kernel(data)
    with patched_full_backtransform():
        return sub.custom_kernel(data)


@torch.no_grad()
def parent_checks(data):
    production = parent(data, False)
    candidate = parent(data, True)
    torch.cuda.synchronize()
    result = {
        "production": check_implementation(data, production),
        "candidate": check_implementation(data, candidate),
        "max_abs_vector_difference": float(
            (production[0] - candidate[0]).abs().amax().item()
        ),
        "max_abs_value_difference": float(
            (production[1] - candidate[1]).abs().amax().item()
        ),
    }
    del production, candidate
    return result


@torch.no_grad()
def evaluate(prototype_pairs, full_pairs, parent_pairs):
    environment = environment_audit()
    data, q, panels, capture_checker = capture_actual()
    execution = list(reversed(panels))
    head = execution[:8]
    tail = execution[-8:]
    result = {
        "experiment": "B200_dense_panel_persistent_shared_q_CUDA",
        "submission_sha256_before": EXPECTED_HASH,
        "submission_sha256_after_capture": source_hash(),
        "submission_modified": False,
        "environment": environment,
        "capture_checker": capture_checker,
        "captured_q_shape": list(q.shape),
        "captured_panel_count": len(panels),
        "prototype_slices": {},
        "roofline": None,
        "full31": None,
        "actual_checks": None,
        "rotations": [],
        "parent_timing": None,
        "decision": "RUNNING",
    }

    for label, selection in (("head8", head), ("tail8", tail)):
        checks = numerical_comparison(q, selection)
        timing = paired_timing(
            lambda s=selection: production_apply(q, s),
            lambda s=selection: persistent_apply(q, s),
            prototype_pairs,
            label,
        )
        result["prototype_slices"][label] = {
            "selection": selection_info(selection),
            "numerical": checks,
            "timing": timing,
        }

    result["roofline"] = linear_full_prediction(
        result["prototype_slices"]["head8"],
        result["prototype_slices"]["tail8"],
        sum(int(item[1].shape[1]) for item in execution),
        len(execution),
    )
    production_full_reference_ms = 1.84
    predicted_saving = (
        production_full_reference_ms
        - result["roofline"]["conservative_full31_ms"]
    )
    result["roofline"]["production_reference_ms"] = production_full_reference_ms
    result["roofline"]["predicted_saving_ms"] = predicted_saving

    prototype_finite = all(
        row["numerical"]["finite"]
        for row in result["prototype_slices"].values()
    )
    # A permissive go/no-go threshold: build full31 if the conservative fit
    # is within 0.2 ms of the requested 0.35-ms saving.  Full measurement is
    # the authority.
    build_full = prototype_finite and predicted_saving >= 0.15
    result["roofline"]["build_full31"] = build_full

    if build_full:
        full_checks = numerical_comparison(q, execution)
        full_timing = paired_timing(
            lambda: production_apply(q, execution),
            lambda: persistent_apply(q, execution),
            full_pairs,
            "full31",
        )
        full_saving = full_timing["median_paired_saving_ms"]
        result["full31"] = {
            "selection": selection_info(execution),
            "numerical": full_checks,
            "timing": full_timing,
            "stage_gate_saving_ms": 0.35,
            "stage_gate_passed": bool(
                full_checks["finite"] and full_saving >= 0.35
            ),
        }
        if result["full31"]["stage_gate_passed"]:
            result["actual_checks"] = parent_checks(data)
            if result["actual_checks"]["candidate"][0]:
                for global_seed in ROTATIONS:
                    declared = _combine(DECLARED_SEED, global_seed)
                    rotated = matrix_for(declared)
                    row = {
                        "global_seed": global_seed,
                        "declared_seed": declared,
                        "evaluator_seed": benchmark_input_seed(declared),
                        "checks": parent_checks(rotated),
                    }
                    result["rotations"].append(row)
                    print(
                        f"rotation={global_seed} candidate={row['checks']['candidate'][0]}",
                        flush=True,
                    )
                    del rotated
                rotations_ok = all(
                    row["checks"]["candidate"][0]
                    for row in result["rotations"]
                )
                if rotations_ok:
                    result["parent_timing"] = paired_timing(
                        lambda: parent(data, False),
                        lambda: parent(data, True),
                        parent_pairs,
                        "parent",
                    )

    if result["parent_timing"] is not None:
        result["decision"] = "PROMOTE_PERSISTENT_SHARED_Q_CUDA"
    elif result["full31"] is not None:
        result["decision"] = "NO_GO_FULL31_STAGE_OR_STRICT_GATE"
    else:
        result["decision"] = "NO_GO_EIGHT_PANEL_ROOFLINE"
    result["submission_sha256_at_finish"] = source_hash()
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prototype-pairs", type=int, default=8)
    parser.add_argument("--full-pairs", type=int, default=12)
    parser.add_argument("--parent-pairs", type=int, default=32)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "results/b200_dense_panel_persistent_cuda.json",
    )
    args = parser.parse_args()
    result = evaluate(
        args.prototype_pairs, args.full_pairs, args.parent_pairs
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(
        json.dumps(
            {
                "prototype_slices": result["prototype_slices"],
                "roofline": result["roofline"],
                "full31": result["full31"],
                "actual_checks": result["actual_checks"],
                "parent_timing": result["parent_timing"],
                "decision": result["decision"],
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
