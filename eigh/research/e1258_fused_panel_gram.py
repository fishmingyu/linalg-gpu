"""E1258: form strict-lower V.T@V from the panel producer's cluster DSM."""

from contextlib import contextmanager
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import statistics

import torch

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research import e1255_inplace_active_dense_to_band as inplace
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "8e47ad00bc49087fd3d0a2ffda4b46fe6dd62b453dfedf976b235a1499f6f165"
OUTPUT = ROOT / "results/e1258_fused_panel_gram.json"
ORIGINAL_DENSE_TO_BAND = sub.dense_to_band32


def fused_panel_source():
    source = sub._N1024_GAU_PANEL_SOURCE
    template_start = source.index(
        "template <int ROWS, int COLS, int N, int VEC_SIZE>"
    )
    first_wrapper = source.index("\nextern \"C\"", template_start)
    source = source[:first_wrapper]
    source = source.replace(
        "#include <cuda_fp16.h>",
        "#include <cuda_fp16.h>\n#include <cooperative_groups.h>\n"
        "namespace cg = cooperative_groups;",
        1,
    )
    signature = (
        "void qr2_gau_panel_body(const float* input, float* output, "
        "float* tau, float *v_fp32, __half *v_fp16) {"
    )
    source = source.replace(
        signature,
        signature.replace(") {", ", float* gram) {"),
        1,
    )
    end = source.rfind("\n}")
    if end < template_start:
        raise RuntimeError("panel template tail not found")
    fused = r'''

  // Both 16-column reflector shards are still resident.  Compute disjoint
  // production-order strict-lower entries directly through DSM, avoiding a
  // global V reload and the separate cluster4 Gram kernel.
  cg::cluster_group gram_cluster = cg::this_cluster();
  gram_cluster.sync();
  float* shard0 = gram_cluster.map_shared_rank(reflectors, 0);
  float* shard1 = gram_cluster.map_shared_rank(reflectors, 1);
  constexpr int ENTRIES = 32 * 31 / 2;
  constexpr int PER_CTA = ENTRIES / 2;
  #pragma unroll
  for (int item = 0; item < 2; ++item) {
    const int local = tid + item * blockDim.x;
    const int ordinal = rank * PER_CTA + local;
    if (local < PER_CTA && ordinal < ENTRIES) {
      const int row = (1 + (int)sqrtf(1.0f + 8.0f * ordinal)) / 2;
      const int col = ordinal - row * (row - 1) / 2;
      const float* vr = row < 16
          ? shard0 + row * ROWS : shard1 + (row - 16) * ROWS;
      const float* vc = col < 16
          ? shard0 + col * ROWS : shard1 + (col - 16) * ROWS;
      float value = 0.0f;
      #pragma unroll 1
      for (int k = 0; k < ROWS; ++k)
        value = fmaf(vr[k], vc[k], value);
      gram[(long long)batch * 32 * 32 + row * 32 + col] = value;
    }
  }
  gram_cluster.sync();
'''
    source = source[:end] + fused + source[end:]
    wrappers = []
    names = []
    for active_start in range(32, 1024, 32):
        rows = 1024 - active_start
        name = f"e1258_panel_gram_n1024_r{rows}"
        names.append(name)
        wrappers.append(f'''
extern "C" __global__ __cluster_dims__(2, 1, 1) __launch_bounds__(128, 1)
void {name}(const float* input, float* output, float* tau,
            float* v_fp32, __half* v_fp16, float* gram) {{
  qr2_gau_panel_body<{rows}, 32, 1024, 4>(
      input, output, tau, v_fp32, v_fp16, gram);
}}
''')
    return source + "".join(wrappers), tuple(names)


@lru_cache(maxsize=1)
def panel_kernels():
    source, names = fused_panel_source()
    image = sub._fast_nvrtc_compile(source, names[0])
    return tuple(sub.CUDAKernel(image, name) for name in names)


@torch.no_grad()
def candidate_dense_to_band(
    matrix, *, precision="tf32x3", save_panels=True,
    symmetric_update=False, cluster_gram=False,
):
    if not symmetric_update or not cluster_gram or matrix.shape[-1] != 1024:
        return ORIGINAL_DENSE_TO_BAND(
            matrix, precision=precision, save_panels=save_panels,
            symmetric_update=symmetric_update, cluster_gram=cluster_gram,
        )
    batch, n, _ = matrix.shape
    reduced = matrix.clone()
    qr_output = torch.empty_like(matrix)
    tau = torch.empty((batch, n), device=matrix.device)
    panels = []
    for panel_id, panel_start in enumerate(range(0, n - 32, 32)):
        active_start = panel_start + 32
        rows = n - active_start
        v32 = torch.empty(
            (batch, 32, rows), device=matrix.device, dtype=torch.float32
        ).transpose(1, 2)
        v16 = torch.empty(
            (batch, 32, rows), device=matrix.device, dtype=torch.float16
        ).transpose(1, 2)
        triangular = torch.empty(
            (batch, 32, 32), device=matrix.device, dtype=torch.float32
        )
        panel_kernels()[panel_id].launch(
            (batch * 2, 1, 1), (128, 1, 1),
            (
                reduced[:, active_start:, panel_start:panel_start + 32],
                qr_output[:, active_start:, panel_start:panel_start + 32],
                tau[:, panel_start:panel_start + 32], v32, v16, triangular,
            ),
            shared_mem=(rows * 16 + 32) * 4 + 32 * 8,
        )
        if rows == 32:
            factored = qr_output[:, active_start:, panel_start:panel_start + 32]
            identity = torch.eye(32, device=matrix.device).expand(batch, -1, -1)
            reconstructed = torch.tril(factored, diagonal=-1) + identity
            v32 = reconstructed.mT.contiguous().mT
        # The fused producer left the exact strict-lower Gram in triangular;
        # the existing builder may safely transform it in-place after loading.
        sub._t32_kernel().launch(
            (batch, 1, 1), (512, 1, 1),
            (triangular, tau[:, panel_start:panel_start + 32], triangular, n),
            shared_mem=(2 * 32 * 32 + 16 * 16) * 4,
        )
        reduced = inplace.candidate_update(
            reduced, v32, triangular, active_start=active_start,
            precision=precision,
        )
        if save_panels:
            panels.append((active_start, v32, triangular))
    return reduced, panels


@contextmanager
def patched(candidate):
    sub.dense_to_band32 = candidate_dense_to_band if candidate else ORIGINAL_DENSE_TO_BAND
    try:
        yield
    finally:
        sub.dense_to_band32 = ORIGINAL_DENSE_TO_BAND


def elapsed(function):
    clear_l2_cache()
    begin, end = torch.cuda.Event(True), torch.cuda.Event(True)
    begin.record(); output = function(); end.record(); end.synchronize()
    value = float(begin.elapsed_time(end)); del output
    return value


def paired(base, candidate, pairs=24):
    base(); candidate(); torch.cuda.synchronize()
    old, new, savings = [], [], []
    for index in range(pairs):
        order = ((False, base), (True, candidate))
        if index & 1:
            order = tuple(reversed(order))
        local = {}
        for label, function in order:
            local[label] = elapsed(function)
        old.append(local[False]); new.append(local[True])
        savings.append(local[False] - local[True])
    return {
        "base_median_ms": statistics.median(old),
        "candidate_median_ms": statistics.median(new),
        "paired_saving_median_ms": statistics.median(savings),
        "wins": sum(value > 0 for value in savings),
        "pairs": pairs,
    }


@torch.no_grad()
def main():
    digest = hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()
    if digest != EXPECTED:
        raise RuntimeError(digest)
    data = generate_input(60, 1024, 2, benchmark_input_seed(770002), "mixed")
    captured = []
    old_exact = sub._e549_owned_exact1024

    def capture(matrix):
        captured.append(matrix)
        return old_exact(matrix)

    sub._e549_owned_exact1024 = capture
    try:
        sub.custom_kernel(data); torch.cuda.synchronize()
    finally:
        sub._e549_owned_exact1024 = old_exact
    exact = captured[0]
    native = sub._e549_native_band32_mask(exact)
    dense = exact[~native].contiguous()

    def stage(candidate):
        with patched(candidate), inplace.patched(True):
            return sub.dense_to_band32(
                dense, precision="tf32", save_panels=True,
                symmetric_update=True, cluster_gram=True,
            )

    reference, reference_panels = stage(False)
    proposed, proposed_panels = stage(True)
    panel_equal = all(
        torch.equal(a[2], b[2])
        for a, b in zip(reference_panels, proposed_panels)
    )

    def parent(candidate):
        with patched(candidate), inplace.patched(True):
            return sub.custom_kernel(data)

    production = parent(False)
    candidate = parent(True)
    result = {
        "experiment": "E1258 fused panel DSM Gram",
        "submission_sha256": EXPECTED,
        "reduced_bitwise": bool(torch.equal(reference, proposed)),
        "triangular_panels_bitwise": panel_equal,
        "reduced_max_abs": float((reference - proposed).abs().amax()),
        "q_max_abs": float((production[0] - candidate[0]).abs().amax()),
        "l_max_abs": float((production[1] - candidate[1]).abs().amax()),
        "checker": list(check_implementation(data, candidate)),
        "stage_timing": paired(lambda: stage(False), lambda: stage(True)),
        "parent_timing": paired(lambda: parent(False), lambda: parent(True)),
        "submission_modified": False,
    }
    result["decision"] = (
        "PROMOTE_TO_ROTATIONS"
        if result["checker"][0] and result["triangular_panels_bitwise"]
        and result["parent_timing"]["paired_saving_median_ms"] > 0
        else "NO_GO"
    )
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
