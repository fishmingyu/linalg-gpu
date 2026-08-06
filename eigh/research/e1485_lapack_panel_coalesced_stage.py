"""E1485: coalesced input staging for compact LAPACK Householder panels.

NCU shows 44.3% of p0's issue interval in L1TEX scoreboard stalls and only a
5.26% L1 hit rate.  Production gives each warp eight columns, so neighboring
lanes issue vector loads from 32 different rows.  Stage each row with one
coalesced warp into a +1 padded row-major shared view, then load the exact same
FP32 values into the existing per-warp column registers without bank conflicts.
The buffer is reused for column-major reflectors after one CTA barrier; all
Householder arithmetic and output ordering remain unchanged.
"""

from __future__ import annotations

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
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "60029b20fd297b98d128eb3807a8ed47a74532200d25f10da413a10a9c925cbc"
OUTPUT = ROOT / "results/e1485_lapack_panel_coalesced_stage.json"
ORIGINAL_ROOT_PANELS = sub._lapack_active256_panel_kernels
ORIGINAL_CHILD_PANELS = sub._lapack_child_active128_panel_kernels
ORIGINAL_ROOT = sub._lapack_active256_complete
ORIGINAL_CHILD = sub._lapack_child_active128_complete


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


class StagedPanel:
    def __init__(self, kernel, rows):
        self.kernel = kernel
        self.rows = rows

    def launch(self, grid, block, args, **kwargs):
        kwargs["shared_mem"] = int(kwargs["shared_mem"]) + self.rows * 4
        return self.kernel.launch(grid, block, args, **kwargs)


def apply_stage(source: str) -> str:
    tau_anchor = "float* taus = reflectors + ROWS * COLS;  // [COLS]"
    tau_padded = (
        "constexpr int STAGE_PITCH = COLS + 1;\n"
        "  float* taus = reflectors + ROWS * STAGE_PITCH;  // [COLS]"
    )
    count = source.count(tau_anchor)
    if count < 2:
        raise RuntimeError(f"expected panel tau anchors, got {count}")
    source = source.replace(tau_anchor, tau_padded)

    load = '''  float columns[ROW_ITEMS][8];
  for (int item = 0; item < ROW_ITEMS; ++item) {
    const int row = item * 32 + lane;
    if (row < ROWS) {
      ldg_f32<8>(columns[item], input + row * N + warp * 8);
    } else {
      for (int i = 0; i < 8; ++i) columns[item][i] = 0.0f;
    }
  }
'''
    staged = '''  // Coalesce global input by row.  Padding makes the later
  // lane-major transpose load conflict-free: bank=(row+column) mod 32.
  for (int row = warp; row < ROWS; row += blockDim.x / 32) {
    if (lane < COLS / 4) {
      float values[4];
      ldg_f32<4>(values, input + row * N + lane * 4);
      #pragma unroll
      for (int item = 0; item < 4; ++item)
        reflectors[row * STAGE_PITCH + lane * 4 + item] = values[item];
    }
  }
  __syncthreads();

  float columns[ROW_ITEMS][8];
  for (int item = 0; item < ROW_ITEMS; ++item) {
    const int row = item * 32 + lane;
    if (row < ROWS) {
      #pragma unroll
      for (int i = 0; i < 8; ++i)
        columns[item][i] = reflectors[
            row * STAGE_PITCH + warp * 8 + i];
    } else {
      #pragma unroll
      for (int i = 0; i < 8; ++i) columns[item][i] = 0.0f;
    }
  }
  // No warp may overwrite the staging view with a column-major reflector
  // until every warp has copied its eight columns into registers.
  __syncthreads();
'''
    load_count = source.count(load)
    if load_count < 2:
        raise RuntimeError(f"expected panel load anchors, got {load_count}")
    return source.replace(load, staged)


def root_source():
    p0_old = '''__launch_bounds__(384, 1)
void qr2_gau_n512_p0(const float* input, float* output, float* tau, float* v_fp32, __half* v_fp16) {
  constexpr int ROWS=512, COLS=96, N=512;'''
    p1_old = '''__launch_bounds__(384, 1)
void qr2_gau_n512_p1(const float* input, float* output, float* tau, float* v_fp32, __half* v_fp16) {
  constexpr int ROWS=416, COLS=96, N=512;'''
    names = ("e1485_root_p0_staged", "e1485_root_p1_staged")
    p0_new = f'''__launch_bounds__(384, 1)
void {names[0]}(const float* input, float* output, float* tau, float* v_fp32, __half* v_fp16) {{
  constexpr int ROWS=512, COLS=96, N=256;'''
    p1_new = f'''__launch_bounds__(384, 1)
void {names[1]}(const float* input, float* output, float* tau, float* v_fp32, __half* v_fp16) {{
  constexpr int ROWS=416, COLS=96, N=256;'''
    source = sub._N512_GAU_PANEL_SOURCE
    if source.count(p0_old) != 1 or source.count(p1_old) != 1:
        raise RuntimeError("root wrapper changed")
    source = source.replace(p0_old, p0_new, 1).replace(p1_old, p1_new, 1)
    source = sub._lapack_active256_compact_strides(source)
    return apply_stage(source), names


def child_source():
    p0_old = '''__launch_bounds__(384, 1)
void qr2_gau_n512_p0(const float* input, float* output, float* tau, float* v_fp32, __half* v_fp16) {
  constexpr int ROWS=512, COLS=96, N=512;'''
    name = "e1485_child_p0_staged"
    p0_new = f'''__launch_bounds__(384, 1)
void {name}(const float* input, float* output, float* tau, float* v_fp32, __half* v_fp16) {{
  constexpr int ROWS=256, COLS=96, N=128;'''
    source = sub._N512_GAU_PANEL_SOURCE
    if source.count(p0_old) != 1:
        raise RuntimeError("child wrapper changed")
    source = source.replace(p0_old, p0_new, 1)
    source = (
        source.replace("input += batch * N * N;", "input += batch * 256 * 128;")
        .replace("output += batch * N * N;", "output += batch * 256 * 128;")
        .replace("tau += batch * N;", "tau += batch * 128;")
    )
    return apply_stage(source), name


@lru_cache(maxsize=1)
def staged_panels():
    root_text, root_names = root_source()
    root_image = sub._fast_nvrtc_compile(root_text, root_names[0])
    root = (
        StagedPanel(sub.CUDAKernel(root_image, root_names[0]), 512),
        StagedPanel(sub.CUDAKernel(root_image, root_names[1]), 416),
        ORIGINAL_ROOT_PANELS()[2],
    )
    child_text, child_name = child_source()
    child_image = sub._fast_nvrtc_compile(child_text, child_name)
    child = (
        StagedPanel(sub.CUDAKernel(child_image, child_name), 256),
        ORIGINAL_CHILD_PANELS()[1],
    )
    return root, child


@contextmanager
def patched(mode: str | None):
    if mode is not None:
        root, child = staged_panels()
        production_root = ORIGINAL_ROOT_PANELS()
        if mode == "root_p0":
            sub._lapack_active256_panel_kernels = lambda: (
                root[0], production_root[1], production_root[2]
            )
        elif mode == "root_p1":
            sub._lapack_active256_panel_kernels = lambda: (
                production_root[0], root[1], production_root[2]
            )
        elif mode == "root_both":
            sub._lapack_active256_panel_kernels = lambda: root
        elif mode == "child_p0":
            sub._lapack_child_active128_panel_kernels = lambda: child
        elif mode == "all":
            sub._lapack_active256_panel_kernels = lambda: root
            sub._lapack_child_active128_panel_kernels = lambda: child
        else:
            raise ValueError(mode)
    try:
        yield
    finally:
        sub._lapack_active256_panel_kernels = ORIGINAL_ROOT_PANELS
        sub._lapack_child_active128_panel_kernels = ORIGINAL_CHILD_PANELS


@torch.no_grad()
def run(function, value, mode):
    with patched(mode):
        return function(value)


def elapsed(function):
    clear_l2_cache()
    begin, end = torch.cuda.Event(True), torch.cuda.Event(True)
    begin.record()
    output = function()
    end.record()
    end.synchronize()
    value = float(begin.elapsed_time(end))
    del output
    return value


def paired(base, candidate, pairs=20):
    for function in (base, candidate, candidate, base):
        output = function()
        del output
    rows = []
    for index in range(pairs):
        order = (("base", base), ("candidate", candidate))
        if index & 1:
            order = order[::-1]
        rows.append({name: elapsed(function) for name, function in order})
    savings = [row["base"] - row["candidate"] for row in rows]
    return {
        "base_median_ms": statistics.median(row["base"] for row in rows),
        "candidate_median_ms": statistics.median(
            row["candidate"] for row in rows
        ),
        "paired_saving_median_ms": statistics.median(savings),
        "wins": sum(value > 0 for value in savings),
        "pairs": pairs,
        "savings_ms": savings,
    }


@torch.no_grad()
def main():
    if digest() != EXPECTED:
        raise RuntimeError(digest())
    staged_panels()
    data = generate_input(
        640,
        512,
        0,
        benchmark_input_seed(780001),
        "lapack_dense_even_spectrum",
    )
    captured = {"root": [], "child": []}

    def root_capture(matrix):
        captured["root"].append(matrix.detach().clone())
        return ORIGINAL_ROOT(matrix)

    def child_capture(matrix):
        if not captured["child"]:
            captured["child"].append(matrix.detach().clone())
        return ORIGINAL_CHILD(matrix)

    sub._lapack_active256_complete = root_capture
    sub._lapack_child_active128_complete = child_capture
    try:
        baseline = sub.custom_kernel(data)
    finally:
        sub._lapack_active256_complete = ORIGINAL_ROOT
        sub._lapack_child_active128_complete = ORIGINAL_CHILD
    root_input = captured["root"][0]
    child_input = captured["child"][0]

    stages = {}
    for mode in ("root_p0", "root_p1", "root_both"):
        stages[mode] = paired(
            lambda: run(ORIGINAL_ROOT, root_input, None),
            lambda m=mode: run(ORIGINAL_ROOT, root_input, m),
            20,
        )
        print(mode, json.dumps(stages[mode]), flush=True)
    stages["child_p0"] = paired(
        lambda: run(ORIGINAL_CHILD, child_input, None),
        lambda: run(ORIGINAL_CHILD, child_input, "child_p0"),
        20,
    )
    print("child_p0", json.dumps(stages["child_p0"]), flush=True)

    selected_root = max(
        ("root_p0", "root_p1", "root_both"),
        key=lambda mode: stages[mode]["paired_saving_median_ms"],
    )
    root_gain = stages[selected_root]["paired_saving_median_ms"]
    child_gain = stages["child_p0"]["paired_saving_median_ms"]
    if root_gain >= 0.05 and child_gain >= 0.05 and selected_root == "root_both":
        selected = "all"
    elif root_gain >= 0.05:
        selected = selected_root
    elif child_gain >= 0.05:
        selected = "child_p0"
    else:
        selected = None

    if selected is not None:
        trial = run(sub.custom_kernel, data, selected)
        checker = list(check_implementation(data, trial))
        difference = {
            "q_bitwise": bool(torch.equal(baseline[0], trial[0])),
            "l_bitwise": bool(torch.equal(baseline[1], trial[1])),
            "q_max_abs": float((baseline[0] - trial[0]).abs().amax()),
            "l_max_abs": float((baseline[1] - trial[1]).abs().amax()),
        }
        parent = (
            paired(
                lambda: run(sub.custom_kernel, data, None),
                lambda: run(sub.custom_kernel, data, selected),
                24,
            )
            if checker[0]
            else None
        )
    else:
        checker = difference = parent = None

    result = {
        "experiment": "E1485 LAPACK coalesced panel staging",
        "submission_sha256": EXPECTED,
        "ncu_basis": {
            "sm_throughput_percent": 17.96,
            "achieved_occupancy_percent": 10.89,
            "no_eligible_percent": 76.49,
            "long_scoreboard_percent": 44.25,
            "l1_hit_percent": 5.26,
        },
        "stages": stages,
        "selected": selected,
        "checker": checker,
        "difference": difference,
        "parent": parent,
        "decision": (
            "CONTINUE_ROTATIONS"
            if parent and parent["paired_saving_median_ms"] >= 0.10
            else "NO_GO"
        ),
        "submission_sha256_at_finish": digest(),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
