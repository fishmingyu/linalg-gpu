"""E1259: bitwise cluster2 Gram using paired FP32 FMA accumulators."""

from contextlib import contextmanager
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
OUTPUT = ROOT / "results/e1259_cluster2_fma2_gram.json"
ORIGINAL = sub._e834_entry_sharded_gram_t32_kernel
NAME = "e1259_cluster2_fma2_gram_t32"


def kernel():
    source = sub._E834_ENTRY_SHARDED_GRAM_T32_SOURCE
    source = source.replace(sub._E834_ENTRY_SHARDED_GRAM_T32_NAME, NAME, 1)
    source = source.replace("__cluster_dims__(4, 1, 1)", "__cluster_dims__(2, 1, 1)", 1)
    source = source.replace("constexpr int CLUSTER = 4;", "constexpr int CLUSTER = 2;", 1)
    source = source.replace(
        "constexpr int ENTRIES_PER_CTA = 128;",
        "constexpr int ENTRIES_PER_CTA = 248;",
        1,
    )
    old = r'''  const int ordinal = rank * ENTRIES_PER_CTA + tid;
  if (tid < ENTRIES_PER_CTA && ordinal < ENTRIES) {
    const int row = (1 + (int)sqrtf(1.0f + 8.0f * ordinal)) / 2;
    const int col = ordinal - row * (row - 1) / 2;
    float value = 0.0f;
    for (int k = 0; k < panel_rows; ++k) {
      value = fmaf(
          panel[panel_base + k + (long long)row * panel_rows],
          panel[panel_base + k + (long long)col * panel_rows], value);
    }
    entries[ordinal] = value;
  }'''
    new = r'''  const int ordinal0 = rank * ENTRIES_PER_CTA + tid;
  if (tid < 120) {
    const int ordinal1 = ordinal0 + 128;
    const int row0 = (1 + (int)sqrtf(1.0f + 8.0f * ordinal0)) / 2;
    const int col0 = ordinal0 - row0 * (row0 - 1) / 2;
    const int row1 = (1 + (int)sqrtf(1.0f + 8.0f * ordinal1)) / 2;
    const int col1 = ordinal1 - row1 * (row1 - 1) / 2;
    float value[2] = {0.0f, 0.0f};
    for (int k = 0; k < panel_rows; ++k) {
      float left[2] = {
        panel[panel_base + k + (long long)row0 * panel_rows],
        panel[panel_base + k + (long long)row1 * panel_rows]};
      float right[2] = {
        panel[panel_base + k + (long long)col0 * panel_rows],
        panel[panel_base + k + (long long)col1 * panel_rows]};
      fma_f32x2(value, left, right);
    }
    entries[ordinal0] = value[0];
    entries[ordinal1] = value[1];
  } else if (tid < 128) {
    const int row = (1 + (int)sqrtf(1.0f + 8.0f * ordinal0)) / 2;
    const int col = ordinal0 - row * (row - 1) / 2;
    float value = 0.0f;
    for (int k = 0; k < panel_rows; ++k)
      value = fmaf(
          panel[panel_base + k + (long long)row * panel_rows],
          panel[panel_base + k + (long long)col * panel_rows], value);
    entries[ordinal0] = value;
  }'''
    if source.count(old) != 1:
        raise RuntimeError("Gram body changed")
    source = source.replace(old, new, 1)
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source, NAME), NAME)


class Launcher:
    def __init__(self):
        self.kernel = kernel()

    def launch(self, grid, block, args, shared_mem=0):
        self.kernel.launch(
            (args[0].shape[0] * 2, 1, 1), block, args,
            shared_mem=shared_mem,
        )


@contextmanager
def patched(launcher):
    sub._e834_entry_sharded_gram_t32_kernel = (
        ORIGINAL if launcher is None else lambda: launcher
    )
    try:
        yield
    finally:
        sub._e834_entry_sharded_gram_t32_kernel = ORIGINAL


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
    launcher = Launcher()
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

    def stage(which):
        with inplace.patched(True), patched(which):
            return sub.dense_to_band32(
                dense, precision="tf32", save_panels=True,
                symmetric_update=True, cluster_gram=True,
            )

    reference, ref_panels = stage(None)
    candidate, new_panels = stage(launcher)
    panel_bitwise = all(
        torch.equal(a[2], b[2]) for a, b in zip(ref_panels, new_panels)
    )

    def parent(which):
        with inplace.patched(True), patched(which):
            return sub.custom_kernel(data)

    output = parent(launcher)
    result = {
        "experiment": "E1259 cluster2 fma2 Gram",
        "submission_sha256": EXPECTED,
        "reduced_bitwise": bool(torch.equal(reference, candidate)),
        "panels_bitwise": panel_bitwise,
        "checker": list(check_implementation(data, output)),
        "stage_timing": paired(lambda: stage(None), lambda: stage(launcher)),
        "parent_timing": paired(lambda: parent(None), lambda: parent(launcher)),
        "submission_modified": False,
    }
    result["decision"] = (
        "PROMOTE_TO_ROTATIONS" if result["reduced_bitwise"]
        and result["checker"][0]
        and result["parent_timing"]["paired_saving_median_ms"] > 0
        else "NO_GO"
    )
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
