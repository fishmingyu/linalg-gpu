"""E833: cluster4 entry-sharded, production-order strict-lower Gram/T32.

Unlike E822/E832, this does not split the k reduction.  Four CTAs own disjoint
strict-lower Gram entries, and every entry retains production's scalar FP32
FMA order over all panel rows.  Rank zero gathers the disjoint entries through
DSM and runs the unchanged 512-thread T32 builder.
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
from research import e822_standalone_cluster_gram_t32 as standalone
from research import e832_cluster_gram_compensated as e832
from research.tmp_mixed1024_owned import mixed_labels
from utils import clear_l2_cache


OUTPUT = ROOT / "results/e833_cluster_entry_sharded_gram.json"
LOG = ROOT / "results/e833_cluster_entry_sharded_gram.log"
PAIRS = 16
CLUSTER = 4
LOWER_ENTRIES = 32 * 31 // 2
SHARED_BYTES = (LOWER_ENTRIES + 2 * 32 * 32 + 16 * 16) * 4


BODY = r'''
extern "C" __global__ __cluster_dims__(4, 1, 1) __launch_bounds__(512, 1)
void e833_cluster4_entry_sharded(
    const float* __restrict__ panel,
    const float* __restrict__ tau,
    float* __restrict__ output,
    int panel_rows,
    long long tau_stride) {
  constexpr int K = 32;
  constexpr int CLUSTER = 4;
  constexpr int ENTRIES = K * (K - 1) / 2;
  constexpr int ENTRIES_PER_CTA = 128;
  const int tid = threadIdx.x;
  cg::cluster_group cluster = cg::this_cluster();
  const int rank = cluster.block_rank();
  const int batch = blockIdx.x / CLUSTER;
  const long long panel_base = (long long)batch * panel_rows * K;
  const float* tau_b = tau + (long long)batch * tau_stride;
  float* output_b = output + (long long)batch * K * K;

  extern __shared__ float storage[];
  float* entries = storage;
  float* lower = entries + ENTRIES;
  float* inverse = lower + K * K;
  float* mid = inverse + K * K;

  const int ordinal = rank * ENTRIES_PER_CTA + tid;
  if (tid < ENTRIES_PER_CTA && ordinal < ENTRIES) {
    // Strict-lower row r owns ordinals r*(r-1)/2 ... r*(r+1)/2-1.
    const int row = (1 + (int)sqrtf(1.0f + 8.0f * ordinal)) / 2;
    const int col = ordinal - row * (row - 1) / 2;
    float value = 0.0f;
    for (int k = 0; k < panel_rows; ++k) {
      value = fmaf(
          panel[panel_base + k + (long long)row * panel_rows],
          panel[panel_base + k + (long long)col * panel_rows],
          value);
    }
    entries[ordinal] = value;
  }
  cluster.sync();

  if (rank == 0) {
    for (int index = tid; index < K * K; index += blockDim.x)
      lower[index] = 0.0f;
    __syncthreads();
    for (int item = tid; item < ENTRIES; item += blockDim.x) {
      const int owner = item / ENTRIES_PER_CTA;
      const float* remote = cluster.map_shared_rank(entries, owner);
      const int row = (1 + (int)sqrtf(1.0f + 8.0f * item)) / 2;
      const int col = item - row * (row - 1) / 2;
      lower[row * K + col] = remote[item];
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
'''


def compile_kernel():
    source = sub._N352_GAU_T_SOURCE.replace(
        "#include <cuda_fp16.h>",
        "#include <cuda_fp16.h>\n#include <cooperative_groups.h>\n"
        "namespace cg = cooperative_groups;",
        1,
    ) + BODY
    name = "e833_cluster4_entry_sharded"
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source, name), name)


@torch.no_grad()
def launch(kernel, panels, tau, outputs):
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
    old, new, saving = [], [], []
    for index in range(PAIRS):
        order = ((False, old_fn), (True, new_fn))
        if index & 1:
            order = tuple(reversed(order))
        row = {}
        for label, function in order:
            row[label] = elapsed(function)
        old.append(row[False]); new.append(row[True]); saving.append(row[False] - row[True])
    return {
        "old_median_ms": statistics.median(old),
        "new_median_ms": statistics.median(new),
        "paired_saving_median_ms": statistics.median(saving),
        "wins": sum(value > 0 for value in saving),
        "old_samples_ms": old,
        "new_samples_ms": new,
        "paired_savings_ms": saving,
    }


@torch.no_grad()
def main():
    base.assert_hash("e833_start")
    environment_start = e832.environment("e833_start")
    kernel = compile_kernel()
    data = generate_input(60, base.N, 2, base.EFFECTIVE_SEED, "mixed")
    labels = mixed_labels(60, base.N, base.EFFECTIVE_SEED)
    _, _, _, exact_mask = base.route_masks(data)
    exact = data[exact_mask].contiguous()
    exact_labels = labels[exact_mask]
    band_id = list(ref._MIXED_PROFILES).index("band")
    dense20 = exact[exact_labels != band_id].contiguous()
    snapshots, _, panels, tau = base.capture_panel_snapshots(dense20)
    del snapshots

    reference = standalone.allocate_outputs(panels)
    candidate = standalone.allocate_outputs(panels)
    old_fn = lambda: standalone.launch_baseline(panels, tau, reference)
    new_fn = lambda: launch(kernel, panels, tau, candidate)
    old_fn(); new_fn(); torch.cuda.synchronize()
    deltas = []
    all_bitwise = True
    for panel_id in range(len(panels)):
        difference = (candidate[panel_id] - reference[panel_id]).abs()
        equal = bool(torch.equal(candidate[panel_id], reference[panel_id]))
        all_bitwise &= equal
        deltas.append(
            {
                "panel_id": panel_id,
                "bitwise": equal,
                "max_abs": float(difference.max().item()),
                "different_elements": int((candidate[panel_id] != reference[panel_id]).sum().item()),
            }
        )
    timing = paired(old_fn, new_fn)
    check = None
    if all_bitwise and timing["paired_saving_median_ms"] >= 1.5:
        check = e832.exact_check("entry_shard", kernel, data, exact)

    result = {
        "experiment": "E833 cluster4 entry-sharded production-order Gram/T32",
        "snapshot_sha256": base.EXPECTED_HASH,
        "environment_start": environment_start,
        "all_panels_bitwise": all_bitwise,
        "panel_deltas": deltas,
        "timing": timing,
        "check": check,
        "decision": "GO" if check is not None
        and check["exact31"][0]
        and check["parent60"][0]
        and len(check["rotations"]) == 2
        and all(item["checker"][0] for item in check["rotations"])
        else "NO_GO",
        "environment_finish": e832.environment("e833_finish"),
        "submission_sha256_at_finish": base.assert_hash("e833_finish"),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    LOG.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
