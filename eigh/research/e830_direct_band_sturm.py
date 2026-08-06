"""E830: direct bandwidth-32 Sturm/twisted-solve throughput lower bound."""

from __future__ import annotations

from collections import Counter
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys

import torch
import triton


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
SOURCE = ROOT / "archive/e813_candidate_504cd8ce/submission.py"
EXPECTED_HASH = "504cd8ce463dc221440f521fd96da83f05715e42c236615fe0e5512248796841"
GPU_UUID = "98a64eff-8576-c204-4c2a-bd1ded23cc72"
OUTPUT = ROOT / "results/e830_direct_band_sturm_504cd8ce.json"
LOG = ROOT / "results/e830_direct_band_sturm_504cd8ce.log"


def load_submission():
    spec = importlib.util.spec_from_file_location("e830_submission", SOURCE)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot import {SOURCE}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


sub = load_submission()
from reference import generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def environment(stage: str):
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    uuid = str(props.uuid)
    current = int(torch.cuda.current_stream().cuda_stream)
    default = int(torch.cuda.default_stream().cuda_stream)
    if uuid != GPU_UUID or current != default:
        raise RuntimeError(f"environment mismatch uuid={uuid} stream={current}/{default}")
    text = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid,gpu_uuid,used_memory",
         "--format=csv,noheader,nounits"], text=True,
    )
    foreign = []
    for line in text.splitlines():
        fields = [part.strip() for part in line.split(",")]
        if (len(fields) >= 3 and fields[1].removeprefix("GPU-") == uuid
                and int(fields[0]) != os.getpid()):
            foreign.append(fields)
    if foreign:
        raise RuntimeError(f"foreign GPU2 process at {stage}: {foreign}")
    return {
        "stage": stage, "name": props.name, "uuid": uuid,
        "multiprocessor_count": props.multi_processor_count,
        "current_stream": current, "default_stream": default,
        "foreign_processes": foreign, "archive_hash": digest(SOURCE),
        "active_hash": digest(ROOT / "submission.py"),
    }


def sturm_source(n: int, name: str) -> str:
    return f'''
#include <cuda_runtime.h>

extern "C" __global__ __launch_bounds__(32, 1)
void {name}(
    const float* __restrict__ matrices,
    const float* __restrict__ lower_bounds,
    const float* __restrict__ upper_bounds,
    int* __restrict__ counts) {{
  constexpr int N = {n};
  constexpr int BW = 32;
  const int lane = threadIdx.x;
  const int linear = blockIdx.x;
  const int matrix = linear / N;
  const int requested = linear - matrix * N;
  const float fraction = ((float)requested + 0.5f) / (float)N;
  const float shift = lower_bounds[matrix]
      + fraction * (upper_bounds[matrix] - lower_bounds[matrix]);
  const long long base = (long long)matrix * N * N;
  extern __shared__ float storage[];
  float* l = storage;
  float* d = l + N * BW;
  __shared__ int negative;
  if (lane == 0) negative = 0;
  __syncwarp();

  #pragma unroll 1
  for (int column = 0; column < N; ++column) {{
    const int first = column > BW ? column - BW : 0;
    float diagonal_sum = 0.0f;
    for (int k = first + lane; k < column; k += 32) {{
      const float value = l[column * BW + (column - k - 1)];
      diagonal_sum = fmaf(value * value, d[k], diagonal_sum);
    }}
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
      diagonal_sum += __shfl_down_sync(0xffffffffu, diagonal_sum, offset);
    if (lane == 0) {{
      float pivot = matrices[base + (long long)column * N + column]
          - shift - diagonal_sum;
      if (pivot < 0.0f) atomicAdd(&negative, 1);
      if (fabsf(pivot) < 1.0e-20f)
        pivot = copysignf(1.0e-20f, pivot == 0.0f ? 1.0f : pivot);
      d[column] = pivot;
    }}
    __syncwarp();

    const int row = column + lane + 1;
    if (row < N) {{
      const int row_first = row > BW ? row - BW : 0;
      const int common_first = row_first > first ? row_first : first;
      float product = 0.0f;
      #pragma unroll 1
      for (int k = common_first; k < column; ++k) {{
        const float row_value = l[row * BW + (row - k - 1)];
        const float column_value = l[column * BW + (column - k - 1)];
        product = fmaf(row_value * column_value, d[k], product);
      }}
      const float source = matrices[base + (long long)row * N + column];
      l[row * BW + lane] = (source - product) / d[column];
    }}
    __syncwarp();
  }}
  if (lane == 0) counts[linear] = negative;
}}
'''


def make_sturm_kernel(n: int):
    name = f"e830_band32_sturm_one_step_n{n}"
    return sub.CUDAKernel(sub._fast_nvrtc_compile(sturm_source(n, name), name), name)


def mixed1024_band():
    data = generate_input(
        60, 1024, 2, benchmark_input_seed(770002), "mixed"
    )
    _, repeated, _, stats = sub._e094_fused_n1024_route(data)
    dynamic = stats[:, 3] / stats[:, 2].clamp_min(1.0e-30)
    ratio = stats[:, 0] / stats[:, 1].clamp_min(1.0e-30).sqrt()
    dense = (dynamic > 1.0e3) & (dynamic < 1.0e6) & (ratio.abs() < 0.5)
    clustered = (dynamic < 1.01) & (ratio > 1.0) & ~repeated
    repeated = repeated & ~(dense | clustered)
    exact = ~(dense | repeated | clustered)
    exact_input = data[exact].contiguous()
    native = sub._e549_native_band32_mask(exact_input)
    dense_input = exact_input[~native].contiguous()
    native_input = exact_input[native].contiguous()
    reduced, _ = sub.dense_to_band32(
        dense_input, precision="tf32", save_panels=False, symmetric_update=True
    )
    band = torch.cat((reduced, native_input), dim=0)
    torch.cuda.synchronize()
    return data, exact_input, band, {
        "exact": int(exact.sum().item()),
        "dense_reduced": int((~native).sum().item()),
        "native_band": int(native.sum().item()),
    }


def mixed512_native_band():
    data = generate_input(
        640, 512, 2, benchmark_input_seed(770001), "mixed"
    )
    _, stats = sub._e154_fused_n512_route(data)
    batch = data.shape[0]
    route_ids = torch.empty((batch,), device=data.device, dtype=torch.int32)
    counts = torch.zeros((9,), device=data.device, dtype=torch.int32)
    sub._e185_mixed512_route_ids_kernel[(1,)](
        stats, route_ids, counts, batch=batch,
        BLOCK=triton.next_power_of_2(batch), num_warps=8, num_stages=1,
    )
    _, order = torch.sort(route_ids)
    host_counts = [int(value) for value in counts.cpu().tolist()]
    starts = [0]
    for count in host_counts:
        starts.append(starts[-1] + count)
    band = data.index_select(0, order)[starts[3]:starts[4]].contiguous()
    torch.cuda.synchronize()
    return band, host_counts


def gershgorin_bounds(matrix):
    diagonal = matrix.diagonal(dim1=-2, dim2=-1)
    radius = matrix.abs().sum(dim=-1) - diagonal.abs()
    lower = (diagonal - radius).amin(dim=-1)
    upper = (diagonal + radius).amax(dim=-1)
    return lower.contiguous(), upper.contiguous()


def launch_sturm(kernel, matrix, lower, upper):
    batch, n, _ = matrix.shape
    counts = torch.empty((batch, n), device=matrix.device, dtype=torch.int32)
    kernel.launch(
        (batch * n, 1, 1), (32, 1, 1),
        (matrix, lower, upper, counts),
        shared_mem=(n * 32 + n) * 4,
    )
    return counts


def measure(function, repeats=5):
    for _ in range(2):
        output = function(); del output
    torch.cuda.synchronize()
    samples = []
    for _ in range(repeats):
        clear_l2_cache()
        begin = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        begin.record(); output = function(); end.record(); end.synchronize()
        samples.append(float(begin.elapsed_time(end))); del output
    return {"median_ms": statistics.median(samples), "samples_ms": samples}


def validate_counts(matrix, lower, upper, counts, eigenvalues):
    n = matrix.shape[-1]
    fraction = (torch.arange(n, device=matrix.device) + 0.5) / float(n)
    shifts = lower[:, None] + fraction[None, :] * (upper - lower)[:, None]
    reference = (eigenvalues[:, None, :] < shifts[:, :, None]).sum(dim=-1)
    difference = (counts.to(reference.dtype) - reference).abs()
    return {
        "exact_fraction": float((difference == 0).float().mean().item()),
        "within_one_fraction": float((difference <= 1).float().mean().item()),
        "max_count_error": int(difference.max().item()),
        "mean_count_error": float(difference.float().mean().item()),
    }


def cluster_widths(eigenvalues, relative_threshold=1.0e-5):
    widths = []
    per_matrix = []
    host = eigenvalues.cpu()
    for values in host:
        scale = max(float(values.abs().max()), 1.0e-30)
        threshold = relative_threshold * scale
        local = []
        begin = 0
        for index in range(1, values.numel()):
            if float(abs(values[index] - values[index - 1])) > threshold:
                if index - begin > 1:
                    local.append(index - begin)
                begin = index
        if values.numel() - begin > 1:
            local.append(values.numel() - begin)
        widths.extend(local)
        per_matrix.append(local)
    return widths, per_matrix


def orthogonalization_screen(widths, n, device):
    histogram = Counter(widths)
    frames = {
        width: torch.randn((count, n, width), device=device)
        for width, count in histogram.items()
    }

    def run():
        outputs = []
        for width in sorted(frames):
            outputs.append(torch.linalg.qr(frames[width], mode="reduced").Q)
        return outputs

    timing = measure(run, 3) if frames else {"median_ms": 0.0, "samples_ms": []}
    return {
        "relative_gap_threshold": 1.0e-5,
        "cluster_count": len(widths),
        "clustered_columns": sum(widths),
        "maximum_width": max(widths, default=1),
        "width_histogram": {str(key): value for key, value in sorted(histogram.items())},
        "batched_qr_timing": timing,
    }


def arithmetic(n, batch, steps, clock_rate_khz, sms):
    bw = 32
    fma_per_factor = 0
    divisions_per_factor = 0
    for column in range(n):
        first = max(0, column - bw)
        fma_per_factor += column - first
        for row in range(column + 1, min(n, column + bw + 1)):
            common_first = max(max(0, row - bw), first)
            fma_per_factor += column - common_first
            divisions_per_factor += 1
    factors = batch * n * steps
    fp32_flops = 2 * factors * fma_per_factor
    # Deliberately optimistic: 128 FP32 lanes/SM, one FMA/lane/cycle, with no
    # issue, dependency, division, shared-memory, or occupancy loss.
    optimistic_fp32_fma_tflops = (
        sms * 128 * 2 * (clock_rate_khz * 1.0e3) / 1.0e12
    )
    return {
        "n": n, "batch": batch, "bandwidth": bw, "steps": steps,
        "factors": factors,
        "fma_per_factor": fma_per_factor,
        "divisions_per_factor": divisions_per_factor,
        "fp32_flops": fp32_flops,
        "total_fp32_divisions": factors * divisions_per_factor,
        "required_fp32_tflops_for_20p5ms": fp32_flops / 20.5e-3 / 1.0e12,
        "optimistic_device_fp32_fma_tflops": optimistic_fp32_fma_tflops,
        "required_fraction_of_optimistic_fma_ceiling": (
            fp32_flops / 20.5e-3 / 1.0e12 / optimistic_fp32_fma_tflops
        ),
        "note": (
            "Near-eigenvalue Sturm signs require FP32 pivot recurrence; the "
            "column dependency does not admit an ordinary TF32 GEMM replacement. "
            "The optimistic FMA ceiling ignores tens of billions of dependent "
            "FP32 divisions, so it is not an achievable throughput estimate."
        ),
    }


@torch.no_grad()
def main():
    if digest(SOURCE) != EXPECTED_HASH:
        raise RuntimeError("archive hash mismatch")
    start = environment("start")
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    _, exact_input, band1024, route_counts = mixed1024_band()
    lower1024, upper1024 = gershgorin_bounds(band1024)
    kernel1024 = make_sturm_kernel(1024)
    counts1024 = launch_sturm(kernel1024, band1024, lower1024, upper1024)
    torch.cuda.synchronize()
    timing1024 = measure(
        lambda: launch_sturm(kernel1024, band1024, lower1024, upper1024), 5
    )
    eigenvalues1024 = torch.linalg.eigvalsh(band1024)
    torch.cuda.synchronize()
    validation1024 = validate_counts(
        band1024, lower1024, upper1024, counts1024, eigenvalues1024
    )
    widths, per_matrix = cluster_widths(eigenvalues1024)
    orthogonalization = orthogonalization_screen(widths, 1024, band1024.device)

    band512, route_counts512 = mixed512_native_band()
    lower512, upper512 = gershgorin_bounds(band512)
    kernel512 = make_sturm_kernel(512)
    counts512 = launch_sturm(kernel512, band512, lower512, upper512)
    torch.cuda.synchronize()
    timing512 = measure(
        lambda: launch_sturm(kernel512, band512, lower512, upper512), 5
    )
    eigenvalues512 = torch.linalg.eigvalsh(band512)
    validation512 = validate_counts(
        band512, lower512, upper512, counts512, eigenvalues512
    )

    full42_1024 = 42.0 * timing1024["median_ms"]
    full42_512 = 42.0 * timing512["median_ms"]
    result = {
        "experiment": "E830 direct B32 Sturm and inverse-iteration lower bound",
        "measurement_source": str(SOURCE.relative_to(ROOT)),
        "measurement_hash": EXPECTED_HASH,
        "environment_start": start,
        "mixed1024": {
            "shape": list(band1024.shape), "route_counts": route_counts,
            "one_sturm_step": timing1024,
            "sturm_validation": validation1024,
            "42_step_bisection_lower_bound_ms": full42_1024,
            "43_factor_bisection_plus_one_inverse_lower_bound_ms": (
                43.0 * timing1024["median_ms"]
            ),
            "complete_band_eigensolver_target_ms": 20.5,
            "arithmetic": arithmetic(
                1024, band1024.shape[0], 42,
                props.clock_rate, props.multi_processor_count,
            ),
            "resource_lower_bounds": {
                "ctas_per_step": int(band1024.shape[0] * 1024),
                "dynamic_shared_bytes_per_cta": (1024 * 32 + 1024) * 4,
                "one_cta_per_sm_waves": math.ceil(
                    band1024.shape[0] * 1024 / props.multi_processor_count
                ),
                "required_speedup_over_measured_42_steps": full42_1024 / 20.5,
                "optimistic_64x_warp_occupancy_bound_ms": full42_1024 / 64.0,
            },
            "cluster_orthogonalization": orthogonalization,
            "cluster_widths_per_matrix": per_matrix,
        },
        "mixed512_cross_check": {
            "shape": list(band512.shape), "route_counts": route_counts512,
            "one_sturm_step": timing512,
            "sturm_validation": validation512,
            "42_step_bisection_lower_bound_ms": full42_512,
            "43_factor_bisection_plus_one_inverse_lower_bound_ms": (
                43.0 * timing512["median_ms"]
            ),
            "arithmetic": arithmetic(
                512, band512.shape[0], 42,
                props.clock_rate, props.multi_processor_count,
            ),
            "resource_lower_bounds": {
                "ctas_per_step": int(band512.shape[0] * 512),
                "dynamic_shared_bytes_per_cta": (512 * 32 + 512) * 4,
                "required_speedup_over_measured_42_steps_to_20p5ms": (
                    full42_512 / 20.5
                ),
                "optimistic_64x_warp_occupancy_bound_ms": full42_512 / 64.0,
            },
        },
        "decision": (
            "NO_GO_42_STEP_LOWER_BOUND"
            if full42_1024 > 20.5 else "NEEDS_FULL_DIRECT_SOLVER"
        ),
        "production_modified": False,
        "environment_finish": environment("finish"),
        "finish_hash": digest(SOURCE),
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    lines = [
        f"mixed1024 shape={list(band1024.shape)} counts={route_counts}",
        f"n1024 one_step={timing1024['median_ms']:.6f}ms full42={full42_1024:.6f}ms validation={validation1024}",
        f"clusters={orthogonalization}",
        f"n512 one_step={timing512['median_ms']:.6f}ms full42={full42_512:.6f}ms validation={validation512}",
        f"decision={result['decision']}",
    ]
    LOG.write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
