"""E880: resource and latency gate for a 2048x48 cluster2 QR panel.

Research-only.  This reuses the production cluster2 Householder panel design,
halves each CTA's ownership to 24 columns, and specializes the column vector
width to two so the 2048-row register tile remains feasible.  It does not
modify submission.py.
"""

from __future__ import annotations

import json
import statistics
from pathlib import Path

import torch

import submission as sub


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results/e880_n2048_panel48_gate_3d079df5.json"
KERNEL_NAME = "e880_qr2_gau_n2048_p48"


def source() -> str:
    code = sub._N1024_GAU_PANEL_SOURCE
    code = code.replace(
        "if constexpr (vec == 4)\n    asm volatile(\"ld.global.relaxed.cta.L1::no_allocate.v4.f32",
        "if constexpr (vec == 2)\n"
        "    asm volatile(\"ld.global.relaxed.cta.L1::no_allocate.v2.f32 {%0, %1}, [%2];\"\n"
        "                : \"=f\"(dst[0]), \"=f\"(dst[1]) : \"l\"(src));\n"
        "  if constexpr (vec == 4)\n"
        "    asm volatile(\"ld.global.relaxed.cta.L1::no_allocate.v4.f32",
        1,
    )
    # Keeping two copies of every v entry was useful for fma.f32x2 at 1024
    # rows but crosses the register limit at 2048 rows.  A single v array and
    # two scalar accumulators lower the live set from about 256 to 192 floats.
    old = """      float v[ROW_ITEMS][2];
      for (int item = 0; item < ROW_ITEMS; ++item) {
        const int row = item * 32 + lane;
        const float value = row < ROWS ? reflectors[col * ROWS + row] : 0.0f;
        v[item][0] = value;
        v[item][1] = value;
      }
      for (int pair = 0; pair < VEC_SIZE/2; ++pair) {
        float dot[2] = {};
        for (int item = 0; item < ROW_ITEMS; ++item)
          fma_f32x2(dot, &columns[item][pair * 2], v[item]);
        dot[0] = warp_sum(dot[0]) * negative_tau;
        dot[1] = warp_sum(dot[1]) * negative_tau;
        for (int item = 0; item < ROW_ITEMS; ++item)
          fma_f32x2(&columns[item][pair * 2], v[item], dot);
      }
"""
    new = """      float v[ROW_ITEMS];
      for (int item = 0; item < ROW_ITEMS; ++item) {
        const int row = item * 32 + lane;
        v[item] = row < ROWS ? reflectors[col * ROWS + row] : 0.0f;
      }
      for (int pair = 0; pair < VEC_SIZE/2; ++pair) {
        float dot[2] = {};
        for (int item = 0; item < ROW_ITEMS; ++item) {
          dot[0] += columns[item][pair * 2] * v[item];
          dot[1] += columns[item][pair * 2 + 1] * v[item];
        }
        dot[0] = warp_sum(dot[0]) * negative_tau;
        dot[1] = warp_sum(dot[1]) * negative_tau;
        for (int item = 0; item < ROW_ITEMS; ++item) {
          columns[item][pair * 2] += v[item] * dot[0];
          columns[item][pair * 2 + 1] += v[item] * dot[1];
        }
      }
"""
    if code.count(old) != 1:
        raise RuntimeError(f"expected one remote block, found {code.count(old)}")
    code = code.replace(old, new)
    local_old = old.replace(
        "reflectors[col * ROWS + row]",
        "reflectors[local_col * ROWS + row]",
    )
    local_new = new.replace(
        "reflectors[col * ROWS + row]",
        "reflectors[local_col * ROWS + row]",
    )
    if code.count(local_old) != 1:
        raise RuntimeError(f"expected one local block, found {code.count(local_old)}")
    code = code.replace(local_old, local_new)
    tau_store = """  if (lane < VEC_SIZE / 4) {
    float tmp[4];
    reinterpret_cast<float4 *>(tmp)[0] = reinterpret_cast<float4 *>(taus)[panel_id * (VEC_SIZE/4) + lane];
    stg_f32<4>(tau + (panel_id * (VEC_SIZE/4) + lane) * 4, tmp);
  }
"""
    tau_store_v2 = """  if constexpr (VEC_SIZE == 2) {
    if (lane == 0) {
      float tmp[2] = {taus[panel_id * 2], taus[panel_id * 2 + 1]};
      stg_f32<2>(tau + panel_id * 2, tmp);
    }
  } else if (lane < VEC_SIZE / 4) {
    float tmp[4];
    reinterpret_cast<float4 *>(tmp)[0] = reinterpret_cast<float4 *>(taus)[panel_id * (VEC_SIZE/4) + lane];
    stg_f32<4>(tau + (panel_id * (VEC_SIZE/4) + lane) * 4, tmp);
  }
"""
    if code.count(tau_store) != 1:
        raise RuntimeError("failed to find cluster-panel tau store")
    code = code.replace(tau_store, tau_store_v2)
    code += f'''\n
extern "C" __global__ __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1)
void {KERNEL_NAME}(const float* input, float* output, float* tau,
                   float* v32, __half* v16) {{
  qr2_gau_panel_body<2048, 48, 2048, 2>(input, output, tau, v32, v16);
}}
'''
    return code


def elapsed(fn, prepare, repeats: int = 31) -> list[float]:
    for _ in range(5):
        prepare()
        fn()
    torch.cuda.synchronize()
    samples = []
    for _ in range(repeats):
        prepare()
        begin = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        begin.record()
        fn()
        end.record()
        end.synchronize()
        samples.append(float(begin.elapsed_time(end)))
    return samples


@torch.no_grad()
def main() -> None:
    torch.manual_seed(880)
    device = torch.device("cuda")
    batch, rows, cols = 8, 2048, 48
    h = torch.zeros((batch, rows, rows), device=device)
    original = torch.randn((batch, rows, cols), device=device)
    h[:, :, :cols] = original
    tau = torch.empty((batch, rows), device=device)
    v32 = torch.empty((batch, cols, rows), device=device).transpose(1, 2)
    v16 = torch.empty(
        (batch, cols, rows), device=device, dtype=torch.float16
    ).transpose(1, 2)
    kernel = sub.CUDAKernel(
        sub._fast_nvrtc_compile(source(), KERNEL_NAME), KERNEL_NAME
    )
    shared = (rows * (cols // 2) + cols) * 4 + cols * 8

    def launch() -> None:
        kernel.launch(
            (batch * 2, 1, 1),
            (384, 1, 1),
            (h[:, :, :cols], h[:, :, :cols], tau[:, :cols], v32, v16),
            shared_mem=shared,
        )

    launch()
    torch.cuda.synchronize()
    # Build thin Q explicitly only for validation.  The production design
    # will assemble compact-WY blocks and replay them with GEMMs.
    identity = torch.eye(rows, device=device)[:, :cols]

    def replay(reverse: bool) -> torch.Tensor:
        result = identity.expand(batch, -1, -1).clone()
        order = range(cols - 1, -1, -1) if reverse else range(cols)
        for column in order:
            vector = v32[:, :, column]
            result -= vector[:, :, None] * (
                tau[:, column, None]
                * torch.bmm(vector[:, None, :], result).squeeze(1)
            )[:, None, :]
        return result

    q = replay(True)
    q_forward = replay(False)
    r = torch.triu(h[:, :cols, :cols])
    residual = (q @ r - original).norm() / original.norm()
    forward_residual = (q_forward @ r - original).norm() / original.norm()
    orthogonality = (
        q.mT @ q - torch.eye(cols, device=device)
    ).norm() / cols**0.5

    validation = {
        "tau_abs_max": float(tau[:, :cols].abs().max()),
        "v32_abs_max": float(v32.abs().max()),
        "v32_norm": float(v32.norm()),
        "factored_abs_max": float(h[:, :, :cols].abs().max()),
        "factored_norm": float(h[:, :, :cols].norm()),
    }
    samples = elapsed(
        launch, lambda: h[:, :, :cols].copy_(original)
    )
    result = {
        "experiment": "E880 n2048x48 cluster2 panel resource gate",
        "source_sha256": "3d079df5860a8c2c9da93643bea4b3d573b7350d506e51e4db5cd3e2e6c5b475",
        "shape": [batch, rows, cols],
        "cluster_ctas": 2,
        "threads_per_cta": 384,
        "columns_per_cta": 24,
        "shared_bytes_per_cta": shared,
        "median_ms": statistics.median(samples),
        "min_ms": min(samples),
        "samples_ms": samples,
        "relative_factor_residual": float(residual),
        "relative_factor_residual_forward": float(forward_residual),
        "relative_thin_orthogonality": float(orthogonality),
        "tau_abs_max": validation["tau_abs_max"],
        "v32_abs_max": validation["v32_abs_max"],
        "v32_norm": validation["v32_norm"],
        "original_abs_max": float(original.abs().max()),
        "factored_abs_max": validation["factored_abs_max"],
        "factored_norm": validation["factored_norm"],
        "finite": bool(torch.isfinite(h[:, :, :cols]).all().item()),
        "gate": {
            "compile_and_launch": True,
            "panel_target_ms": 0.30,
            "pass": statistics.median(samples) <= 0.30,
        },
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
