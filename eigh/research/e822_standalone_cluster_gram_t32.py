"""E822 follow-up: standalone cluster2/4/8 DSM strict-lower Gram/T32.

Each CTA accumulates one contiguous panel-row slice.  Rank zero combines the
DSM partials in rank order and reuses the production 512-thread T32 builder.
This removes Gram work from the QR critical path and sweeps B200 residency for
the actual dense20 x 31 panels.  submission.py remains untouched.
"""

from __future__ import annotations

import json
from pathlib import Path
import statistics
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import reference as ref
import submission as sub
from reference import generate_input
from research import e822_cluster_resident_gram_t32 as base
from research.tmp_mixed1024_owned import mixed_labels
from utils import clear_l2_cache


OUTPUT = ROOT / "results/e822_standalone_cluster_gram_t32.json"
LOG = ROOT / "results/e822_standalone_cluster_gram_t32.log"
PAIRS = 16
CLUSTERS = (2, 4, 8)
SHARED_BYTES = (3 * 32 * 32 + 16 * 16) * 4


CLUSTER_BODY = r'''
template <int CLUSTER>
__device__ __forceinline__ void e822_cluster_gram_t32_body(
    const float* __restrict__ panel,
    const float* __restrict__ tau,
    float* __restrict__ output,
    int panel_rows,
    long long tau_stride) {
  constexpr int K = 32;
  const int tid = threadIdx.x;
  const int rank = blockIdx.x % CLUSTER;
  const int batch = blockIdx.x / CLUSTER;
  const long long panel_base = (long long)batch * panel_rows * K;
  const float* tau_b = tau + (long long)batch * tau_stride;
  float* output_b = output + (long long)batch * K * K;
  cg::cluster_group cluster = cg::this_cluster();

  extern __shared__ float storage[];
  float* partial = storage;
  float* lower = partial + K * K;
  float* inverse = lower + K * K;
  float* mid = inverse + K * K;

  const int row_begin = (panel_rows * rank) / CLUSTER;
  const int row_end = (panel_rows * (rank + 1)) / CLUSTER;
  for (int index = tid; index < K * K; index += blockDim.x) {
    const int row = index / K;
    const int col = index - row * K;
    float value = 0.0f;
    if (col < row) {
      for (int k = row_begin; k < row_end; ++k) {
        value = fmaf(
            panel[panel_base + k + (long long)row * panel_rows],
            panel[panel_base + k + (long long)col * panel_rows],
            value);
      }
    }
    partial[index] = value;
  }
  cluster.sync();

  if (rank == 0) {
    for (int index = tid; index < K * K; index += blockDim.x) {
      float value = 0.0f;
      #pragma unroll
      for (int owner = 0; owner < CLUSTER; ++owner) {
        const float* remote = cluster.map_shared_rank(partial, owner);
        value += remote[index];
      }
      lower[index] = value;
    }
    __syncthreads();
    build_t32_inverse_block<K>(lower, tau_b, inverse, mid);
    __syncthreads();
    if (tid < K * K / 8) {
      const int pack = tid;
      const int row = pack / (K / 8);
      const int col = (pack - row * (K / 8)) * 8;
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

extern "C" __global__ __cluster_dims__(2, 1, 1) __launch_bounds__(512, 1)
void e822_standalone_cluster2(
    const float* panel, const float* tau, float* output,
    int panel_rows, long long tau_stride) {
  e822_cluster_gram_t32_body<2>(panel, tau, output, panel_rows, tau_stride);
}

extern "C" __global__ __cluster_dims__(4, 1, 1) __launch_bounds__(512, 1)
void e822_standalone_cluster4(
    const float* panel, const float* tau, float* output,
    int panel_rows, long long tau_stride) {
  e822_cluster_gram_t32_body<4>(panel, tau, output, panel_rows, tau_stride);
}

extern "C" __global__ __cluster_dims__(8, 1, 1) __launch_bounds__(512, 1)
void e822_standalone_cluster8(
    const float* panel, const float* tau, float* output,
    int panel_rows, long long tau_stride) {
  e822_cluster_gram_t32_body<8>(panel, tau, output, panel_rows, tau_stride);
}
'''


_KERNELS = None


def kernels():
    global _KERNELS
    if _KERNELS is None:
        source = sub._N352_GAU_T_SOURCE.replace(
            "#include <cuda_fp16.h>",
            "#include <cuda_fp16.h>\n#include <cooperative_groups.h>\n"
            "namespace cg = cooperative_groups;",
            1,
        ) + CLUSTER_BODY
        names = tuple(f"e822_standalone_cluster{value}" for value in CLUSTERS)
        image = sub._fast_nvrtc_compile(source, names[0])
        _KERNELS = {
            value: sub.CUDAKernel(image, name)
            for value, name in zip(CLUSTERS, names)
        }
    return _KERNELS


def allocate_outputs(panels):
    return [torch.empty_like(panel[2]) for panel in panels]


@torch.no_grad()
def launch_baseline(panels, tau, outputs):
    for panel_id, (active_start, v32, _) in enumerate(panels):
        rows = base.N - active_start
        sub._e197_fused_gram_t32_kernel().launch(
            grid=(v32.shape[0], 1, 1),
            block=(512, 1, 1),
            shared_mem=(2 * 32 * 32 + 16 * 16) * 4,
            args=(
                v32,
                tau[:, panel_id * 32 : (panel_id + 1) * 32],
                outputs[panel_id],
                rows,
                base.N,
            ),
        )
    return outputs


@torch.no_grad()
def launch_candidate(cluster_size, panels, tau, outputs):
    kernel = kernels()[cluster_size]
    for panel_id, (active_start, v32, _) in enumerate(panels):
        rows = base.N - active_start
        kernel.launch(
            grid=(v32.shape[0] * cluster_size, 1, 1),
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
def compare_selected(reference, candidates):
    selected = (0, len(reference) // 2, len(reference) - 1)
    result = {}
    for cluster_size, outputs in candidates.items():
        rows = []
        for panel_id in selected:
            difference = (outputs[panel_id] - reference[panel_id]).abs()
            rows.append(
                {
                    "panel_id": panel_id,
                    "rows": base.N - (panel_id + 1) * 32,
                    "bitwise_equal": bool(torch.equal(outputs[panel_id], reference[panel_id])),
                    "max_abs": float(difference.max().item()),
                    "mean_abs": float(difference.mean().item()),
                    "different_elements": int((outputs[panel_id] != reference[panel_id]).sum().item()),
                    "finite": bool(torch.isfinite(outputs[panel_id]).all().item()),
                }
            )
        result[str(cluster_size)] = rows
    return result


@torch.no_grad()
def paired(cluster_size, panels, tau, baseline_outputs, candidate_outputs):
    old_fn = lambda: launch_baseline(panels, tau, baseline_outputs)
    new_fn = lambda: launch_candidate(cluster_size, panels, tau, candidate_outputs)
    old_fn(); new_fn(); new_fn(); old_fn(); torch.cuda.synchronize()
    old, new, savings = [], [], []
    for index in range(PAIRS):
        order = ((False, old_fn), (True, new_fn))
        if index & 1:
            order = tuple(reversed(order))
        row = {}
        for label, function in order:
            row[label] = elapsed(function)
        old.append(row[False]); new.append(row[True]); savings.append(row[False] - row[True])
        print(
            f"cluster={cluster_size} pair={index + 1:02d}/{PAIRS} "
            f"old={old[-1]:.6f} new={new[-1]:.6f} save={savings[-1]:.6f}",
            flush=True,
        )
    return {
        "pairs": PAIRS,
        "baseline_median_ms": statistics.median(old),
        "candidate_median_ms": statistics.median(new),
        "paired_saving_median_ms": statistics.median(savings),
        "candidate_wins": sum(value > 0 for value in savings),
        "baseline_samples_ms": old,
        "candidate_samples_ms": new,
        "paired_savings_ms": savings,
    }


@torch.no_grad()
def main():
    base.assert_hash("standalone_start")
    env_start = base.environment("standalone_start")
    kernels()
    base.assert_hash("standalone_after_compile")
    data = generate_input(60, base.N, 2, base.EFFECTIVE_SEED, "mixed")
    labels = mixed_labels(60, base.N, base.EFFECTIVE_SEED)
    _, _, _, exact_mask = base.route_masks(data)
    exact = data[exact_mask].contiguous()
    exact_labels = labels[exact_mask]
    band_id = list(ref._MIXED_PROFILES).index("band")
    dense20 = exact[exact_labels != band_id].contiguous()
    snapshots, _, panels, tau = base.capture_panel_snapshots(dense20)
    del snapshots

    reference = allocate_outputs(panels)
    launch_baseline(panels, tau, reference)
    candidates = {value: allocate_outputs(panels) for value in CLUSTERS}
    for cluster_size, outputs in candidates.items():
        launch_candidate(cluster_size, panels, tau, outputs)
    torch.cuda.synchronize()
    numerical = compare_selected(reference, candidates)

    timings = {}
    for cluster_size in CLUSTERS:
        timings[str(cluster_size)] = paired(
            cluster_size,
            panels,
            tau,
            reference,
            candidates[cluster_size],
        )
    best = max(
        CLUSTERS,
        key=lambda value: timings[str(value)]["paired_saving_median_ms"],
    )
    best_timing = timings[str(best)]
    selected_finite = all(row["finite"] for row in numerical[str(best)])
    passed = selected_finite and best_timing["paired_saving_median_ms"] >= base.COMPONENT_GATE_MS

    result = {
        "experiment": "E822 standalone cluster DSM Gram/T32 sweep",
        "snapshot_sha256": base.EXPECTED_HASH,
        "environment_start": env_start,
        "design": {
            "batch": int(dense20.shape[0]),
            "panels": len(panels),
            "threads_per_cta": 512,
            "cluster_sizes": list(CLUSTERS),
            "ctas_per_panel": {str(value): int(dense20.shape[0] * value) for value in CLUSTERS},
            "shared_bytes_per_cta": SHARED_BYTES,
            "partial_policy": "contiguous panel-row slices; rank0 DSM combine in ascending cluster rank",
            "association": "differs from production scalar k-order because each slice starts from +0 before rank combine",
        },
        "selected_panel_numerics": numerical,
        "timings": timings,
        "best_cluster_size": best,
        "gate": {
            "required_saving_ms": base.COMPONENT_GATE_MS,
            "selected_finite": selected_finite,
            "paired_saving_ms": best_timing["paired_saving_median_ms"],
            "passed": passed,
        },
        "exact31_continuation": {
            "performed": False,
            "reason": (
                "standalone component gate passed; exact31 continuation required next"
                if passed
                else "standalone 2/4/8 sweep missed the 1.5-ms component gate"
            ),
        },
        "environment_finish": base.environment("standalone_finish"),
        "submission_sha256_at_finish": base.assert_hash("standalone_finish"),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    LOG.write_text(
        f"numerical={numerical}\ntimings={timings}\nbest={best}\ngate={result['gate']}\n"
    )
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
