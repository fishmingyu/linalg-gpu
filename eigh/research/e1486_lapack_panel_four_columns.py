"""E1486: double active warps in LAPACK panels with four columns per warp.

Production assigns eight columns to each of 12 warps.  NCU reports only 10.9%
achieved occupancy and 76.5% cycles without an eligible warp; every lane also
keeps 16x8 FP32 input values live.  Keep the single CTA and shared reflector
layout, but assign four columns to each of 24 warps.  This halves per-thread
column state and doubles latency-hiding warps while preserving the scalar
Householder column sequence and reduction order.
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
OUTPUT = ROOT / "results/e1486_lapack_panel_four_columns.json"
ORIGINAL_ROOT_PANELS = sub._lapack_active256_panel_kernels
ORIGINAL_CHILD_PANELS = sub._lapack_child_active128_panel_kernels
ORIGINAL_ROOT = sub._lapack_active256_complete
ORIGINAL_CHILD = sub._lapack_child_active128_complete


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


class FourColumnPanel:
    def __init__(self, kernel):
        self.kernel = kernel

    def launch(self, grid, block, args, **kwargs):
        return self.kernel.launch(grid, (768, 1, 1), args, **kwargs)


def function_extent(source: str, name: str) -> tuple[int, int]:
    start = source.index(f"void {name}(")
    brace = source.index("{", start)
    depth = 0
    for index in range(brace, len(source)):
        if source[index] == "{":
            depth += 1
        elif source[index] == "}":
            depth -= 1
            if depth == 0:
                return start, index + 1
    raise RuntimeError(f"unterminated function {name}")


def four_column_body(source: str, name: str) -> str:
    start, end = function_extent(source, name)
    body = source[start:end]
    replacements = (
        ("static_assert(COLS % 8 == 0);", "static_assert(COLS % 4 == 0);"),
        ("float columns[ROW_ITEMS][8];", "float columns[ROW_ITEMS][4];"),
        ("ldg_f32<8>(columns[item]", "ldg_f32<4>(columns[item]"),
        ("warp * 8", "warp * 4"),
        ("panel * 8", "panel * 4"),
        ("for (int i = 0; i < 8; ++i)", "for (int i = 0; i < 4; ++i)"),
        ("for (int pair = 0; pair < 4; ++pair)", "for (int pair = 0; pair < 2; ++pair)"),
        ("trailing_col < 8", "trailing_col < 4"),
        ("PANEL_SIZE = 8 * ROWS", "PANEL_SIZE = 4 * ROWS"),
        ("idx < ROWS * 8", "idx < ROWS * 4"),
        ("stg_f32<8>(output", "stg_f32<4>(output"),
    )
    for old, new in replacements:
        if old not in body:
            raise RuntimeError(f"missing four-column anchor: {old}")
        body = body.replace(old, new)
    tau_old = '''  if (lane < 2) {
    float tmp[4];
    reinterpret_cast<float4 *>(tmp)[0] = reinterpret_cast<float4 *>(taus)[warp * 2 + lane];
    stg_f32<4>(tau + (warp * 2 + lane) * 4, tmp);
  }'''
    tau_new = '''  if (lane == 0) {
    float tmp[4];
    reinterpret_cast<float4 *>(tmp)[0] =
        reinterpret_cast<float4 *>(taus)[warp];
    stg_f32<4>(tau + warp * 4, tmp);
  }'''
    if body.count(tau_old) != 1:
        raise RuntimeError("tau emission anchor changed")
    body = body.replace(tau_old, tau_new, 1)
    return source[:start] + body + source[end:]


def root_source():
    p0_old = '''__launch_bounds__(384, 1)
void qr2_gau_n512_p0(const float* input, float* output, float* tau, float* v_fp32, __half* v_fp16) {
  constexpr int ROWS=512, COLS=96, N=512;'''
    p1_old = '''__launch_bounds__(384, 1)
void qr2_gau_n512_p1(const float* input, float* output, float* tau, float* v_fp32, __half* v_fp16) {
  constexpr int ROWS=416, COLS=96, N=512;'''
    names = ("e1486_root_p0_v4", "e1486_root_p1_v4")
    p0_new = f'''__launch_bounds__(768, 1)
void {names[0]}(const float* input, float* output, float* tau, float* v_fp32, __half* v_fp16) {{
  constexpr int ROWS=512, COLS=96, N=256;'''
    p1_new = f'''__launch_bounds__(768, 1)
void {names[1]}(const float* input, float* output, float* tau, float* v_fp32, __half* v_fp16) {{
  constexpr int ROWS=416, COLS=96, N=256;'''
    source = sub._N512_GAU_PANEL_SOURCE
    if source.count(p0_old) != 1 or source.count(p1_old) != 1:
        raise RuntimeError("root wrapper changed")
    source = source.replace(p0_old, p0_new, 1).replace(p1_old, p1_new, 1)
    source = sub._lapack_active256_compact_strides(source)
    for name in names:
        source = four_column_body(source, name)
    return source, names


def child_source():
    p0_old = '''__launch_bounds__(384, 1)
void qr2_gau_n512_p0(const float* input, float* output, float* tau, float* v_fp32, __half* v_fp16) {
  constexpr int ROWS=512, COLS=96, N=512;'''
    name = "e1486_child_p0_v4"
    p0_new = f'''__launch_bounds__(768, 1)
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
    return four_column_body(source, name), name


@lru_cache(maxsize=1)
def four_column_panels():
    root_text, root_names = root_source()
    root_image = sub._fast_nvrtc_compile(root_text, root_names[0])
    root = (
        FourColumnPanel(sub.CUDAKernel(root_image, root_names[0])),
        FourColumnPanel(sub.CUDAKernel(root_image, root_names[1])),
        ORIGINAL_ROOT_PANELS()[2],
    )
    child_text, child_name = child_source()
    child_image = sub._fast_nvrtc_compile(child_text, child_name)
    child = (
        FourColumnPanel(sub.CUDAKernel(child_image, child_name)),
        ORIGINAL_CHILD_PANELS()[1],
    )
    return root, child


@contextmanager
def patched(mode: str | None):
    if mode is not None:
        root, child = four_column_panels()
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
    four_column_panels()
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
        "experiment": "E1486 LAPACK four-column panel ownership",
        "submission_sha256": EXPECTED,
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
