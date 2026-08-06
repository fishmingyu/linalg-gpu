"""E822: fuse scalar strict-lower Gram/T32 into the cluster2 QR panel.

This research-only harness leaves submission.py untouched.  It validates the
resident shared/DSM result against the production qr2 + e197 pair, then times
all 31 dense20 panel components on physical GPU3's default stream.  Full
exact31 continuation is gated on bitwise component equality and >=1.5 ms
isolated saving.
"""

from __future__ import annotations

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

import reference as ref
import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.tmp_mixed1024_owned import mixed_labels
from utils import clear_l2_cache


EXPECTED_HASH = "504cd8ce463dc221440f521fd96da83f05715e42c236615fe0e5512248796841"
EXPECTED_VISIBLE = "3"
EXPECTED_UUID = "d48750bd-4fd9-e0cc-f722-20f4efab25bf"
OUTPUT = ROOT / "results/e822_cluster_resident_gram_t32.json"
LOG = ROOT / "results/e822_cluster_resident_gram_t32.log"
DECLARED_SEED = 770002
EFFECTIVE_SEED = benchmark_input_seed(DECLARED_SEED)
BLOCK = 32
N = 1024
COMPONENT_PAIRS = 16
COMPONENT_GATE_MS = 1.5


def source_hash() -> str:
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def assert_hash(stage: str) -> str:
    observed = source_hash()
    if observed != EXPECTED_HASH:
        raise RuntimeError(f"source drift at {stage}: {observed}")
    return observed


def environment(stage: str) -> dict:
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible != EXPECTED_VISIBLE:
        raise RuntimeError(f"expected physical GPU3, visible={visible!r}")
    device = torch.cuda.current_device()
    props = torch.cuda.get_device_properties(device)
    uuid = str(props.uuid).removeprefix("GPU-")
    if uuid != EXPECTED_UUID:
        raise RuntimeError(f"wrong GPU UUID: {uuid}")
    current = int(torch.cuda.current_stream(device).cuda_stream)
    default = int(torch.cuda.default_stream(device).cuda_stream)
    if current != default:
        raise RuntimeError("default CUDA stream required")
    text = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-compute-apps=pid,gpu_uuid,used_memory",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    foreign = []
    for line in text.splitlines():
        fields = [field.strip() for field in line.split(",")]
        if (
            len(fields) >= 3
            and fields[1].removeprefix("GPU-") == uuid
            and int(fields[0]) != os.getpid()
        ):
            foreign.append(
                {"pid": int(fields[0]), "used_memory_mib": fields[2]}
            )
    if foreign:
        raise RuntimeError(f"foreign GPU3 processes: {foreign}")
    return {
        "stage": stage,
        "cuda_visible_devices": visible,
        "logical_device": device,
        "name": props.name,
        "uuid": uuid,
        "default_stream_verified": True,
        "foreign_processes": foreign,
        "source_sha256": source_hash(),
    }


@torch.no_grad()
def route_masks(matrix: torch.Tensor):
    _, repeated, _, stats = sub._e094_fused_n1024_route(matrix)
    dynamic = stats[:, 3] / stats[:, 2].clamp_min(1.0e-30)
    ratio = stats[:, 0] / stats[:, 1].clamp_min(1.0e-30).sqrt()
    dense = (
        (dynamic > 1.0e3)
        & (dynamic < 1.0e6)
        & (ratio.abs() < 0.5)
    )
    clustered = (dynamic < 1.01) & (ratio > 1.0) & ~repeated
    repeated = repeated & ~(dense | clustered)
    return dense, repeated, clustered, ~(dense | repeated | clustered)


RESIDENT_HELPER = r'''
template <int STRIDE>
__device__ inline void e822_build_t32_inverse_block_128(
    const float* lower,
    const float* tau,
    float* inverse,
    float* mid) {
  constexpr int K = 32;
  constexpr int HALF = 16;
  const int tid = threadIdx.x;
  const int physical_warp = tid / 32;
  const int lane = tid & 31;
  const int half = lane >> 4;
  const int sublane = lane & 15;

  // The production helper has sixteen physical warps.  The resident panel
  // has four; each warp serially owns four independent virtual warp columns.
  #pragma unroll
  for (int virtual_warp = physical_warp; virtual_warp < 16;
       virtual_warp += 4) {
    const int block = virtual_warp >> 3;
    const int local_warp = virtual_warp & 7;
    const int local_col = local_warp * 2 + half;
    const int block_base = block * HALF;
    float x = 0.0f;
    #pragma unroll
    for (int solve_row = 0; solve_row < HALF; ++solve_row) {
      float partial =
          lower[(block_base + solve_row) * STRIDE + block_base + sublane]
          * x;
      partial = warp_sum(partial, HALF);
      const float diagonal = solve_row == local_col ? 1.0f : 0.0f;
      const float value =
          (diagonal - partial) * tau[block_base + solve_row];
      if (solve_row == sublane) {
        x = value;
        inverse[(block_base + solve_row) * STRIDE
                + block_base + local_col] = value;
      }
    }
  }
  __syncthreads();

  for (int index = tid; index < HALF * HALF; index += blockDim.x) {
    const int row = index >> 4;
    const int col = index & 15;
    float accum = 0.0f;
    #pragma unroll
    for (int k = 0; k < HALF; ++k)
      accum += lower[(HALF + row) * STRIDE + k]
          * inverse[k * STRIDE + col];
    mid[index] = accum;
  }
  __syncthreads();

  for (int index = tid; index < HALF * HALF; index += blockDim.x) {
    const int row = index >> 4;
    const int col = index & 15;
    float accum = 0.0f;
    #pragma unroll
    for (int k = 0; k < HALF; ++k)
      accum += inverse[(HALF + row) * STRIDE + HALF + k]
          * mid[k * HALF + col];
    inverse[(HALF + row) * STRIDE + col] = -accum;
  }
}
'''


RESIDENT_EPILOGUE = r'''

  // At this point CTA0 owns V[:,0:16] and CTA1 owns V[:,16:32] in
  // identically addressed shared slots.  CTA1 also retains all 32 taus:
  // rank0's taus arrived through DSM before rank1 constructed its half.
  cg::cluster_group e822_cluster = cg::this_cluster();
  e822_cluster.sync();
  float* e822_scratch = taus + COLS + COLS * 2;
  float* e822_owner_lower =
      e822_cluster.map_shared_rank(e822_scratch, 1);
  float* e822_rank0_v =
      e822_cluster.map_shared_rank(reflectors, 0);
  float* e822_rank1_v =
      e822_cluster.map_shared_rank(reflectors, 1);
  const int e822_cluster_tid = rank * blockDim.x + tid;
  for (int index = e822_cluster_tid; index < COLS * COLS;
       index += 2 * blockDim.x) {
    const int gram_row = index / COLS;
    const int gram_col = index - gram_row * COLS;
    float value = 0.0f;
    if (gram_col < gram_row) {
      #pragma unroll 1
      for (int k = 0; k < ROWS; ++k) {
        float left;
        if constexpr (ROWS == COLS) {
          left = gram_row == COLS - 1
              ? (k == COLS - 1 ? 1.0f : 0.0f)
              : (gram_row < LOCAL_COLS
                    ? e822_rank0_v[gram_row * ROWS + k]
                    : e822_rank1_v[(gram_row - LOCAL_COLS) * ROWS + k]);
        } else {
          left = gram_row < LOCAL_COLS
              ? e822_rank0_v[gram_row * ROWS + k]
              : e822_rank1_v[(gram_row - LOCAL_COLS) * ROWS + k];
        }
        const float right = gram_col < LOCAL_COLS
            ? e822_rank0_v[gram_col * ROWS + k]
            : e822_rank1_v[(gram_col - LOCAL_COLS) * ROWS + k];
        value = fmaf(left, right, value);
      }
    }
    e822_owner_lower[index] = value;
  }
  e822_cluster.sync();

  if (rank == 1) {
    float* e822_inverse = e822_scratch + COLS * COLS;
    float* e822_mid = e822_inverse + COLS * COLS;
    e822_build_t32_inverse_block_128<COLS>(
        e822_scratch, taus, e822_inverse, e822_mid);
    __syncthreads();
    float* e822_output = triangular + (long long)batch * COLS * COLS;
    const int pack = tid;
    const int row = pack / (COLS / 8);
    const int col = (pack - row * (COLS / 8)) * 8;
    float values[8];
    #pragma unroll
    for (int item = 0; item < 8; ++item) {
      const int item_col = col + item;
      values[item] = item_col <= row
          ? e822_inverse[row * COLS + item_col] : 0.0f;
    }
    stg_f32<8>(e822_output + row * COLS + col, values);
  }
  e822_cluster.sync();
'''


def resident_source() -> tuple[str, tuple[str, ...]]:
    source = sub._N1024_GAU_PANEL_SOURCE
    source = source.replace(
        "#include <cuda_fp16.h>",
        "#include <cuda_fp16.h>\n#include <cooperative_groups.h>\n"
        "namespace cg = cooperative_groups;",
        1,
    )
    template_anchor = (
        "template <int ROWS, int COLS, int N, int VEC_SIZE>\n"
        "__device__ __forceinline__ void qr2_gau_panel_body"
    )
    if source.count(template_anchor) != 1:
        raise RuntimeError("qr2 template anchor changed")
    source = source.replace(template_anchor, RESIDENT_HELPER + "\n" + template_anchor, 1)
    old_signature = (
        "void qr2_gau_panel_body(const float* input, float* output, float* tau, "
        "float *v_fp32, __half *v_fp16) {"
    )
    new_signature = (
        "void qr2_gau_panel_body(const float* input, float* output, float* tau, "
        "float *v_fp32, __half *v_fp16, float* triangular) {"
    )
    if source.count(old_signature) != 1:
        raise RuntimeError("qr2 signature anchor changed")
    source = source.replace(old_signature, new_signature, 1)
    wrappers_at = source.index(
        '\n\nextern "C" __global__ __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1)\n'
        "void qr2_gau_n1024_p0"
    )
    source = source[:wrappers_at]
    end_anchor = (
        "  for (int item = 0; item < ROW_ITEMS; ++item) {\n"
        "    const int row = item * 32 + lane;\n"
        "    if (row < ROWS)\n"
        "      stg_f32<VEC_SIZE>(output + row * N + col, columns[item]);\n"
        "  }\n}"
    )
    if source.count(end_anchor) != 1:
        raise RuntimeError(f"qr2 epilogue anchor count={source.count(end_anchor)}")
    source = source.replace(
        end_anchor,
        end_anchor[:-2] + RESIDENT_EPILOGUE + "\n}",
        1,
    )
    names, wrappers = [], []
    for active_start in range(BLOCK, N, BLOCK):
        rows = N - active_start
        name = f"e822_qrgram_n1024_r{rows}_b32"
        names.append(name)
        wrappers.append(
            f'''\nextern "C" __global__ __cluster_dims__(2, 1, 1)
__launch_bounds__(128, 1)
void {name}(const float* input, float* output, float* tau,
            float* v_fp32, __half* v_fp16, float* triangular) {{
  qr2_gau_panel_body<{rows}, 32, 1024, 4>(
      input, output, tau, v_fp32, v_fp16, triangular);
}}
'''
        )
    return source + "".join(wrappers), tuple(names)


_RESIDENT_KERNELS = None


def resident_kernels():
    global _RESIDENT_KERNELS
    if _RESIDENT_KERNELS is None:
        source, names = resident_source()
        image = sub._fast_nvrtc_compile(source, names[0])
        _RESIDENT_KERNELS = tuple(sub.CUDAKernel(image, name) for name in names)
    return _RESIDENT_KERNELS


def panel_shared_bytes(rows: int, resident: bool) -> int:
    base = (rows * (BLOCK // 2) + BLOCK) * 4 + BLOCK * 8
    # lower[32,32], inverse[32,32], mid[16,16]
    return base + ((2 * BLOCK * BLOCK + 16 * 16) * 4 if resident else 0)


def allocate_panel_workspace(batch: int):
    output = torch.empty((batch, N, N), device="cuda", dtype=torch.float32)
    tau = torch.empty((batch, N), device="cuda", dtype=torch.float32)
    v32, v16, triangular = [], [], []
    for active_start in range(BLOCK, N, BLOCK):
        rows = N - active_start
        v32.append(
            torch.empty((batch, BLOCK, rows), device="cuda", dtype=torch.float32)
            .transpose(1, 2)
        )
        v16.append(
            torch.empty((batch, BLOCK, rows), device="cuda", dtype=torch.float16)
            .transpose(1, 2)
        )
        triangular.append(
            torch.empty((batch, BLOCK, BLOCK), device="cuda", dtype=torch.float32)
        )
    return {"output": output, "tau": tau, "v32": v32, "v16": v16,
            "triangular": triangular}


def reconstruct_final_v(output: torch.Tensor, active_start: int):
    factored = output[:, active_start:, N - BLOCK : N]
    identity = torch.eye(BLOCK, device=output.device).expand(output.shape[0], -1, -1)
    return (torch.tril(factored, diagonal=-1) + identity).mT.contiguous().mT


@torch.no_grad()
def launch_baseline_panel(snapshot, panel_id: int, ws):
    panel_start = panel_id * BLOCK
    active_start = panel_start + BLOCK
    rows = N - active_start
    sub._panel_kernels(N)[panel_id].launch(
        grid=(snapshot.shape[0] * 2, 1, 1),
        block=(128, 1, 1),
        shared_mem=panel_shared_bytes(rows, False),
        args=(
            snapshot[:, active_start:, panel_start : panel_start + BLOCK],
            ws["output"][:, active_start:, panel_start : panel_start + BLOCK],
            ws["tau"][:, panel_start : panel_start + BLOCK],
            ws["v32"][panel_id],
            ws["v16"][panel_id],
        ),
    )
    v32 = (
        reconstruct_final_v(ws["output"], active_start)
        if rows == BLOCK else ws["v32"][panel_id]
    )
    sub._e197_fused_gram_t32_kernel().launch(
        grid=(snapshot.shape[0], 1, 1),
        block=(512, 1, 1),
        shared_mem=(BLOCK * BLOCK * 2 + 16 * 16) * 4,
        args=(
            v32,
            ws["tau"][:, panel_start : panel_start + BLOCK],
            ws["triangular"][panel_id],
            rows,
            N,
        ),
    )
    return v32


@torch.no_grad()
def launch_resident_panel(snapshot, panel_id: int, ws):
    panel_start = panel_id * BLOCK
    active_start = panel_start + BLOCK
    rows = N - active_start
    resident_kernels()[panel_id].launch(
        grid=(snapshot.shape[0] * 2, 1, 1),
        block=(128, 1, 1),
        shared_mem=panel_shared_bytes(rows, True),
        args=(
            snapshot[:, active_start:, panel_start : panel_start + BLOCK],
            ws["output"][:, active_start:, panel_start : panel_start + BLOCK],
            ws["tau"][:, panel_start : panel_start + BLOCK],
            ws["v32"][panel_id],
            ws["v16"][panel_id],
            ws["triangular"][panel_id],
        ),
    )
    return (
        reconstruct_final_v(ws["output"], active_start)
        if rows == BLOCK else ws["v32"][panel_id]
    )


@torch.no_grad()
def capture_panel_snapshots(matrix: torch.Tensor):
    batch = matrix.shape[0]
    reduced = matrix.clone()
    snapshots = []
    ws = allocate_panel_workspace(batch)
    panels = []
    for panel_id, panel_start in enumerate(range(0, N - BLOCK, BLOCK)):
        active_start = panel_start + BLOCK
        snapshots.append(reduced.clone())
        v32 = launch_baseline_panel(reduced, panel_id, ws)
        triangular = ws["triangular"][panel_id]
        reduced = sub._e549_symmetric_compact_block_update(
            reduced,
            v32,
            triangular,
            active_start=active_start,
            precision="tf32",
        )
        panels.append((active_start, v32, triangular))
    torch.cuda.synchronize()
    return snapshots, reduced, panels, ws["tau"].clone()


def compare_tensor(left: torch.Tensor, right: torch.Tensor) -> dict:
    difference = (left - right).abs()
    return {
        "bitwise_equal": bool(torch.equal(left, right)),
        "max_abs": float(difference.max().item()),
        "different_elements": int((left != right).sum().item()),
        "finite": bool(torch.isfinite(right).all().item()),
    }


@torch.no_grad()
def validate_components(snapshots, baseline_ws, resident_ws):
    rows = []
    for panel_id, snapshot in enumerate(snapshots):
        baseline_v = launch_baseline_panel(snapshot, panel_id, baseline_ws)
        resident_v = launch_resident_panel(snapshot, panel_id, resident_ws)
        torch.cuda.synchronize()
        panel_start = panel_id * BLOCK
        active_start = panel_start + BLOCK
        rows.append(
            {
                "panel_id": panel_id,
                "rows": N - active_start,
                "output": compare_tensor(
                    baseline_ws["output"][:, active_start:, panel_start : panel_start + BLOCK],
                    resident_ws["output"][:, active_start:, panel_start : panel_start + BLOCK],
                ),
                "tau": compare_tensor(
                    baseline_ws["tau"][:, panel_start : panel_start + BLOCK],
                    resident_ws["tau"][:, panel_start : panel_start + BLOCK],
                ),
                "v32": compare_tensor(baseline_v, resident_v),
                "triangular": compare_tensor(
                    baseline_ws["triangular"][panel_id],
                    resident_ws["triangular"][panel_id],
                ),
            }
        )
    return rows


@torch.no_grad()
def run_component(snapshots, ws, resident: bool):
    launch = launch_resident_panel if resident else launch_baseline_panel
    outputs = []
    for panel_id, snapshot in enumerate(snapshots):
        outputs.append(launch(snapshot, panel_id, ws))
    return outputs


def elapsed(function) -> float:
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
def paired_components(snapshots, baseline_ws, resident_ws):
    baseline = lambda: run_component(snapshots, baseline_ws, False)
    candidate = lambda: run_component(snapshots, resident_ws, True)
    baseline(); candidate(); candidate(); baseline(); torch.cuda.synchronize()
    old, new, savings = [], [], []
    for index in range(COMPONENT_PAIRS):
        order = ((False, baseline), (True, candidate))
        if index & 1:
            order = tuple(reversed(order))
        row = {}
        for label, function in order:
            row[label] = elapsed(function)
        old.append(row[False]); new.append(row[True])
        savings.append(row[False] - row[True])
        print(
            f"pair={index + 1:02d}/{COMPONENT_PAIRS} "
            f"baseline={old[-1]:.6f} resident={new[-1]:.6f} "
            f"saving={savings[-1]:.6f}",
            flush=True,
        )
    return {
        "pairs": COMPONENT_PAIRS,
        "baseline_median_ms": statistics.median(old),
        "resident_median_ms": statistics.median(new),
        "independent_median_saving_ms": statistics.median(old) - statistics.median(new),
        "paired_saving_median_ms": statistics.median(savings),
        "resident_wins": sum(value > 0 for value in savings),
        "baseline_samples_ms": old,
        "resident_samples_ms": new,
        "paired_savings_ms": savings,
    }


@torch.no_grad()
def main() -> None:
    assert_hash("start")
    env_start = environment("start")
    # Compile before allocating the 31 frozen panel snapshots.
    resident_kernels()
    assert_hash("after_compile")

    data = generate_input(60, N, 2, EFFECTIVE_SEED, "mixed")
    labels = mixed_labels(60, N, EFFECTIVE_SEED)
    _, _, _, exact_mask = route_masks(data)
    exact = data[exact_mask].contiguous()
    exact_labels = labels[exact_mask]
    band_id = list(ref._MIXED_PROFILES).index("band")
    dense20 = exact[exact_labels != band_id].contiguous()
    if dense20.shape[0] != 20:
        raise RuntimeError(f"expected dense20 oracle subset, got {dense20.shape[0]}")

    snapshots, baseline_band, baseline_panels, baseline_tau = capture_panel_snapshots(dense20)
    baseline_ws = allocate_panel_workspace(20)
    resident_ws = allocate_panel_workspace(20)
    validation = validate_components(snapshots, baseline_ws, resident_ws)
    all_bitwise = all(
        panel[key]["bitwise_equal"]
        for panel in validation
        for key in ("output", "tau", "v32", "triangular")
    )
    timing = paired_components(snapshots, baseline_ws, resident_ws)
    component_gate = all_bitwise and timing["paired_saving_median_ms"] >= COMPONENT_GATE_MS

    continuation = {
        "performed": False,
        "reason": (
            "component gate passed; exact31 continuation requires a follow-up run"
            if component_gate
            else "component bitwise or 1.5-ms isolated gate failed"
        ),
    }
    result = {
        "experiment": "E822 cluster-resident strict-lower Gram/T32",
        "snapshot_sha256": EXPECTED_HASH,
        "environment_start": env_start,
        "layout_audit": {
            "panel_ctas_per_matrix": 2,
            "threads_per_cta": 128,
            "local_reflector_columns_per_cta": 16,
            "rank0_end_state": "V[:,0:16] in local shared slots 0:16",
            "rank1_end_state": "V[:,16:32] in local shared slots 0:16; taus[0:32] retained",
            "rank0_remote_copy_lifetime": "rank0 V copied to rank1 only for consumption, then overwritten by rank1 local V",
            "gram_owner": "rank1 shared scratch; both CTAs contribute through DSM",
            "maximum_baseline_shared_bytes": panel_shared_bytes(N - BLOCK, False),
            "maximum_resident_shared_bytes": panel_shared_bytes(N - BLOCK, True),
            "resident_extra_shared_bytes": panel_shared_bytes(N - BLOCK, True) - panel_shared_bytes(N - BLOCK, False),
            "shared_lifetime_sufficient": True,
            "full_qr_rewrite_required": False,
            "last_square_panel_special_case": "V[:,31]=e31 reconstructed analytically for strict-lower Gram; emitted V still follows production reconstruction",
        },
        "input": {
            "declared_seed": DECLARED_SEED,
            "effective_seed": EFFECTIVE_SEED,
            "exact_count": int(exact.shape[0]),
            "dense_subset_count": int(dense20.shape[0]),
            "panels": len(snapshots),
            "frozen_snapshot_bytes": sum(item.numel() * item.element_size() for item in snapshots),
        },
        "validation": {
            "all_components_bitwise": all_bitwise,
            "panels": validation,
        },
        "isolated_dense20_x31": timing,
        "gate": {
            "required_saving_ms": COMPONENT_GATE_MS,
            "bitwise_required": True,
            "passed": component_gate,
        },
        "exact31_continuation": continuation,
        "environment_finish": environment("finish"),
        "submission_sha256_at_finish": assert_hash("finish"),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    LOG.write_text(
        "\n".join(
            (
                f"snapshot={EXPECTED_HASH}",
                f"all_bitwise={all_bitwise}",
                f"timing={timing}",
                f"gate={result['gate']}",
                f"continuation={continuation}",
            )
        ) + "\n"
    )
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
