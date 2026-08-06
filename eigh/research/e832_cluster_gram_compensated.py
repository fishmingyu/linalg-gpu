"""E832: preserve cluster4 Gram parallelism with more accurate partial sums.

E822 showed a 3.07-ms isolated win from a four-CTA row split, but ordinary
FP32 partial sums changed T by roughly 1e-6 and failed exact31 after 31 panel
updates.  This screen keeps the same B200 DSM mapping and compares FP64 and
compensated-FP32 partials.  Production remains untouched.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import statistics
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import submission as sub
from eval import _combine
from reference import check_implementation, generate_input
from research import e822_cluster_resident_gram_t32 as base
from research import e822_cluster4_exact31_parent as parent
from research import e822_standalone_cluster_gram_t32 as standalone
from research.benchmark_inputs import benchmark_input_seed
from research.tmp_mixed1024_owned import mixed_labels
from utils import clear_l2_cache


OUTPUT = ROOT / "results/e832_cluster_gram_compensated.json"
LOG = ROOT / "results/e832_cluster_gram_compensated.log"
MODES = ("fp64", "fp64_cast", "kahan")
PAIRS = 10
CLUSTER = 4
SHARED_BYTES = (2 * 32 * 32) * 4 + (32 * 32) * 8 + (16 * 16) * 4


SOURCE = r'''
template <int MODE>
__device__ __forceinline__ void e832_body(
    const float* __restrict__ panel,
    const float* __restrict__ tau,
    float* __restrict__ output,
    int panel_rows,
    long long tau_stride) {
  constexpr int K = 32;
  constexpr int CLUSTER = 4;
  const int tid = threadIdx.x;
  const int rank = blockIdx.x & 3;
  const int batch = blockIdx.x >> 2;
  const long long panel_base = (long long)batch * panel_rows * K;
  const float* tau_b = tau + (long long)batch * tau_stride;
  float* output_b = output + (long long)batch * K * K;
  cg::cluster_group cluster = cg::this_cluster();

  extern __shared__ __align__(16) unsigned char raw[];
  double* partial = reinterpret_cast<double*>(raw);
  float* lower = reinterpret_cast<float*>(partial + K * K);
  float* inverse = lower + K * K;
  float* mid = inverse + K * K;

  const int row_begin = (panel_rows * rank) / CLUSTER;
  const int row_end = (panel_rows * (rank + 1)) / CLUSTER;
  for (int index = tid; index < K * K; index += blockDim.x) {
    const int row = index / K;
    const int col = index - row * K;
    double stored = 0.0;
    if (col < row) {
      if constexpr (MODE == 0 || MODE == 1) {
        double value = 0.0;
        for (int k = row_begin; k < row_end; ++k) {
          const double a = (double)panel[
              panel_base + k + (long long)row * panel_rows];
          const double b = (double)panel[
              panel_base + k + (long long)col * panel_rows];
          value = fma(a, b, value);
        }
        stored = MODE == 1 ? (double)(float)value : value;
      } else {
        float value = 0.0f;
        float correction = 0.0f;
        for (int k = row_begin; k < row_end; ++k) {
          const float product = panel[
              panel_base + k + (long long)row * panel_rows] * panel[
              panel_base + k + (long long)col * panel_rows];
          const float adjusted = product - correction;
          const float next = value + adjusted;
          correction = (next - value) - adjusted;
          value = next;
        }
        stored = (double)value;
      }
    }
    partial[index] = stored;
  }
  cluster.sync();

  if (rank == 0) {
    for (int index = tid; index < K * K; index += blockDim.x) {
      double value = 0.0;
      #pragma unroll
      for (int owner = 0; owner < CLUSTER; ++owner) {
        const double* remote = cluster.map_shared_rank(partial, owner);
        value += remote[index];
      }
      lower[index] = (float)value;
    }
    __syncthreads();
    build_t32_inverse_block<K>(lower, tau_b, inverse, mid);
    __syncthreads();
    if (tid < K * K / 8) {
      const int row = tid / (K / 8);
      const int col = (tid - row * (K / 8)) * 8;
      float values[8];
      #pragma unroll
      for (int item = 0; item < 8; ++item) {
        const int item_col = col + item;
        values[item] = item_col <= row
            ? inverse[row * K + item_col] : 0.0f;
      }
      stg_f32<8>(output_b + row * K + col, values);
    }
  }
  cluster.sync();
}

extern "C" __global__ __cluster_dims__(4, 1, 1) __launch_bounds__(512, 1)
void e832_cluster4_fp64(
    const float* panel, const float* tau, float* output,
    int panel_rows, long long tau_stride) {
  e832_body<0>(panel, tau, output, panel_rows, tau_stride);
}

extern "C" __global__ __cluster_dims__(4, 1, 1) __launch_bounds__(512, 1)
void e832_cluster4_fp64_cast(
    const float* panel, const float* tau, float* output,
    int panel_rows, long long tau_stride) {
  e832_body<1>(panel, tau, output, panel_rows, tau_stride);
}

extern "C" __global__ __cluster_dims__(4, 1, 1) __launch_bounds__(512, 1)
void e832_cluster4_kahan(
    const float* panel, const float* tau, float* output,
    int panel_rows, long long tau_stride) {
  e832_body<2>(panel, tau, output, panel_rows, tau_stride);
}
'''


_KERNELS = None


def environment(stage):
    device = torch.cuda.current_device()
    props = torch.cuda.get_device_properties(device)
    current = int(torch.cuda.current_stream(device).cuda_stream)
    default = int(torch.cuda.default_stream(device).cuda_stream)
    if current != default:
        raise RuntimeError("default CUDA stream required")
    return {
        "stage": stage,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "name": props.name,
        "uuid": str(props.uuid).removeprefix("GPU-"),
        "default_stream_verified": True,
        "source_sha256": base.assert_hash(stage),
    }


def kernels():
    global _KERNELS
    if _KERNELS is None:
        source = sub._N352_GAU_T_SOURCE.replace(
            "#include <cuda_fp16.h>",
            "#include <cuda_fp16.h>\n#include <cooperative_groups.h>\n"
            "namespace cg = cooperative_groups;",
            1,
        ) + SOURCE
        names = tuple(f"e832_cluster4_{mode}" for mode in MODES)
        image = sub._fast_nvrtc_compile(source, names[0])
        _KERNELS = {
            mode: sub.CUDAKernel(image, name)
            for mode, name in zip(MODES, names)
        }
    return _KERNELS


@torch.no_grad()
def launch_candidate(kernel, panels, tau, outputs):
    for panel_id, (active_start, v32, _) in enumerate(panels):
        rows = base.N - active_start
        kernel.launch(
            grid=(v32.shape[0] * CLUSTER, 1, 1),
            block=(512, 1, 1),
            shared_mem=SHARED_BYTES,
            args=(
                v32,
                tau[:, panel_id * 32 : (panel_id + 1) * 32],
                outputs[panel_id],
                rows,
                base.N,
            ),
        )
    return outputs


def elapsed(function):
    clear_l2_cache()
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    begin.record(); output = function(); end.record(); end.synchronize()
    value = float(begin.elapsed_time(end)); del output
    return value


@torch.no_grad()
def paired(old_fn, new_fn):
    old_fn(); new_fn(); new_fn(); old_fn(); torch.cuda.synchronize()
    old, new, savings = [], [], []
    for index in range(PAIRS):
        order = ((False, old_fn), (True, new_fn))
        if index & 1:
            order = tuple(reversed(order))
        row = {}
        for label, function in order:
            row[label] = elapsed(function)
        old.append(row[False]); new.append(row[True])
        savings.append(row[False] - row[True])
    return {
        "old_median_ms": statistics.median(old),
        "new_median_ms": statistics.median(new),
        "paired_saving_median_ms": statistics.median(savings),
        "wins": sum(value > 0 for value in savings),
        "old_samples_ms": old,
        "new_samples_ms": new,
        "paired_savings_ms": savings,
    }


@torch.no_grad()
def exact_check(mode, kernel, data, exact):
    old_kernels = standalone.kernels
    old_shared = standalone.SHARED_BYTES
    old_cluster = parent.CLUSTER
    standalone.kernels = lambda: {CLUSTER: kernel}
    standalone.SHARED_BYTES = SHARED_BYTES
    parent.CLUSTER = CLUSTER
    try:
        exact_output = parent.candidate_exact(exact)
        parent_output = parent.parent_call(data, True)
        result = {
            "exact31": list(check_implementation(exact, exact_output)),
            "parent60": list(check_implementation(data, parent_output)),
            "rotations": [],
        }
        if result["exact31"][0] and result["parent60"][0]:
            for rotation in (17, 5907):
                declared = _combine(base.DECLARED_SEED, rotation)
                rotated = generate_input(
                    60, base.N, 2, benchmark_input_seed(declared), "mixed"
                )
                output = parent.parent_call(rotated, True)
                result["rotations"].append(
                    {
                        "rotation": rotation,
                        "checker": list(check_implementation(rotated, output)),
                    }
                )
                if not result["rotations"][-1]["checker"][0]:
                    break
        return result
    finally:
        standalone.kernels = old_kernels
        standalone.SHARED_BYTES = old_shared
        parent.CLUSTER = old_cluster


@torch.no_grad()
def main():
    base.assert_hash("e832_start")
    environment_start = environment("e832_start")
    compiled = kernels()
    data = generate_input(
        60, base.N, 2, benchmark_input_seed(base.DECLARED_SEED), "mixed"
    )
    labels = mixed_labels(60, base.N, benchmark_input_seed(base.DECLARED_SEED))
    _, _, _, exact_mask = base.route_masks(data)
    exact = data[exact_mask].contiguous()
    exact_labels = labels[exact_mask]
    band_id = list(__import__("reference")._MIXED_PROFILES).index("band")
    dense20 = exact[exact_labels != band_id].contiguous()
    snapshots, _, panels, tau = base.capture_panel_snapshots(dense20)
    del snapshots

    reference = standalone.allocate_outputs(panels)
    old_fn = lambda: standalone.launch_baseline(panels, tau, reference)
    old_fn()
    rows = {}
    for mode in MODES:
        outputs = standalone.allocate_outputs(panels)
        new_fn = lambda k=compiled[mode], o=outputs: launch_candidate(
            k, panels, tau, o
        )
        new_fn(); torch.cuda.synchronize()
        selected = []
        for panel_id in (0, len(panels) // 2, len(panels) - 1):
            difference = (outputs[panel_id] - reference[panel_id]).abs()
            selected.append(
                {
                    "panel_id": panel_id,
                    "max_abs": float(difference.max().item()),
                    "mean_abs": float(difference.mean().item()),
                    "bitwise": bool(torch.equal(outputs[panel_id], reference[panel_id])),
                }
            )
        timing = paired(old_fn, new_fn)
        check = None
        if timing["paired_saving_median_ms"] >= 1.5:
            check = exact_check(mode, compiled[mode], data, exact)
        rows[mode] = {"selected_panel_delta": selected, "timing": timing, "check": check}
        print(mode, json.dumps(rows[mode], sort_keys=True), flush=True)

    result = {
        "experiment": "E832 compensated cluster4 Gram/T32",
        "snapshot_sha256": base.EXPECTED_HASH,
        "environment_start": environment_start,
        "modes": rows,
        "decision": "GO" if any(
            row["check"] is not None
            and row["check"]["exact31"][0]
            and row["check"]["parent60"][0]
            and len(row["check"]["rotations"]) == 2
            and all(item["checker"][0] for item in row["check"]["rotations"])
            for row in rows.values()
        ) else "NO_GO",
        "environment_finish": environment("e832_finish"),
        "submission_sha256_at_finish": base.assert_hash("e832_finish"),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    LOG.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
