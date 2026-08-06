"""E1482: current-source vector-width screen for LAPACK active QR panels.

The current root/child ledgers are dominated by the serial 96-column CUDA
Householder panels.  The shared panel template assigns four adjacent columns
to each warp.  Screen two-column (more warps, shorter local dependency chain)
and eight-column (fewer warps, more local reuse) ownership without changing
the Householder arithmetic or the surrounding QR DAG.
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
OUTPUT = ROOT / "results/e1482_lapack_panel_vector_width.json"
ORIGINAL_ROOT_PANELS = sub._lapack_active256_panel_kernels
ORIGINAL_CHILD_PANELS = sub._lapack_child_active128_panel_kernels
ORIGINAL_ROOT = sub._lapack_active256_complete
ORIGINAL_CHILD = sub._lapack_child_active128_complete


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def add_ldg2(source: str) -> str:
    anchor = '''  if constexpr (vec == 4)
    asm volatile("ld.global.relaxed.cta.L1::no_allocate.v4.f32 {%0, %1, %2, %3}, [%4];"
'''
    replacement = '''  if constexpr (vec == 2)
    asm volatile("ld.global.relaxed.cta.L1::no_allocate.v2.f32 {%0, %1}, [%2];"
                : "=f"(dst[0]), "=f"(dst[1]) : "l"(src));
  if constexpr (vec == 4)
    asm volatile("ld.global.relaxed.cta.L1::no_allocate.v4.f32 {%0, %1, %2, %3}, [%4];"
'''
    if source.count(anchor) != 1:
        raise RuntimeError("ldg4 anchor changed")
    return source.replace(anchor, replacement, 1)


class LaunchWidth:
    def __init__(self, kernel, threads):
        self.kernel = kernel
        self.threads = threads

    def launch(self, grid, block, args, **kwargs):
        return self.kernel.launch(grid, (self.threads, 1, 1), args, **kwargs)


def root_source(vec: int):
    p0_old = '''__launch_bounds__(384, 1)
void qr2_gau_n512_p0(const float* input, float* output, float* tau, float* v_fp32, __half* v_fp16) {
  constexpr int ROWS=512, COLS=96, N=512;'''
    p1_old = '''__launch_bounds__(384, 1)
void qr2_gau_n512_p1(const float* input, float* output, float* tau, float* v_fp32, __half* v_fp16) {
  constexpr int ROWS=416, COLS=96, N=512;'''
    names = (f"e1482_root_p0_v{vec}", f"e1482_root_p1_v{vec}")
    threads = 96 // vec * 32
    p0_new = f'''__launch_bounds__({threads}, 1)
void {names[0]}(const float* input, float* output, float* tau, float* v_fp32, __half* v_fp16) {{
  constexpr int ROWS=512, COLS=96, N=256;'''
    p1_new = f'''__launch_bounds__({threads}, 1)
void {names[1]}(const float* input, float* output, float* tau, float* v_fp32, __half* v_fp16) {{
  constexpr int ROWS=416, COLS=96, N=256;'''
    source = sub._N512_GAU_PANEL_SOURCE
    if source.count(p0_old) != 1 or source.count(p1_old) != 1:
        raise RuntimeError("root wrapper changed")
    source = source.replace(p0_old, p0_new, 1).replace(p1_old, p1_new, 1)
    source = sub._lapack_active256_compact_strides(source)
    for rows in (512, 416):
        old = f"qr2_gau_panel_body<{rows}, 96, 256, 4>"
        new = f"qr2_gau_panel_body<{rows}, 96, 256, {vec}>"
        if source.count(old) != 1:
            raise RuntimeError(f"root body {rows} changed")
        source = source.replace(old, new, 1)
    if vec == 2:
        source = add_ldg2(source)
    return source, names, threads


def child_source(vec: int):
    p0_old = '''__launch_bounds__(384, 1)
void qr2_gau_n512_p0(const float* input, float* output, float* tau, float* v_fp32, __half* v_fp16) {
  constexpr int ROWS=512, COLS=96, N=512;'''
    name = f"e1482_child_p0_v{vec}"
    threads = 96 // vec * 32
    p0_new = f'''__launch_bounds__({threads}, 1)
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
    old = "qr2_gau_panel_body<256, 96, 128, 4>"
    new = f"qr2_gau_panel_body<256, 96, 128, {vec}>"
    if source.count(old) != 1:
        raise RuntimeError("child body changed")
    source = source.replace(old, new, 1)
    if vec == 2:
        source = add_ldg2(source)
    return source, name, threads


@lru_cache(maxsize=None)
def candidate_panels(vec: int):
    root_text, root_names, root_threads = root_source(vec)
    root_image = sub._fast_nvrtc_compile(root_text, root_names[0])
    root = tuple(
        LaunchWidth(sub.CUDAKernel(root_image, name), root_threads)
        for name in root_names
    )
    production_root = ORIGINAL_ROOT_PANELS()
    root = (*root, production_root[2])

    child_text, child_name, child_threads = child_source(vec)
    child_image = sub._fast_nvrtc_compile(child_text, child_name)
    production_child = ORIGINAL_CHILD_PANELS()
    child = (
        LaunchWidth(sub.CUDAKernel(child_image, child_name), child_threads),
        production_child[1],
    )
    return root, child


@contextmanager
def patched(vec: int | None, scope: str = "both"):
    if vec is not None:
        root, child = candidate_panels(vec)
        if scope in ("root", "both"):
            sub._lapack_active256_panel_kernels = lambda: root
        if scope in ("child", "both"):
            sub._lapack_child_active128_panel_kernels = lambda: child
    try:
        yield
    finally:
        sub._lapack_active256_panel_kernels = ORIGINAL_ROOT_PANELS
        sub._lapack_child_active128_panel_kernels = ORIGINAL_CHILD_PANELS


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

    rows = []
    for vec in (2, 8):
        candidate_panels(vec)
        root_timing = paired(
            lambda: ORIGINAL_ROOT(root_input),
            lambda v=vec: run_root(root_input, v),
            16,
        )
        child_timing = paired(
            lambda: ORIGINAL_CHILD(child_input),
            lambda v=vec: run_child(child_input, v),
            16,
        )
        scope = (
            "both"
            if root_timing["paired_saving_median_ms"] > 0.03
            and child_timing["paired_saving_median_ms"] > 0.03
            else (
                "root"
                if root_timing["paired_saving_median_ms"] > 0.03
                else "child"
            )
        )
        stage_go = max(
            root_timing["paired_saving_median_ms"],
            child_timing["paired_saving_median_ms"],
        ) > 0.03
        if stage_go:
            with patched(vec, scope):
                trial = sub.custom_kernel(data)
            checker = list(check_implementation(data, trial))
            difference = {
                "q_max_abs": float((baseline[0] - trial[0]).abs().amax()),
                "l_max_abs": float((baseline[1] - trial[1]).abs().amax()),
            }
            parent = (
                paired(
                    lambda: run_parent(data, None, scope),
                    lambda v=vec: run_parent(data, v, scope),
                    20,
                )
                if checker[0]
                else None
            )
        else:
            checker, difference, parent = None, None, None
        rows.append(
            {
                "vec": vec,
                "selected_scope": scope,
                "root": root_timing,
                "child": child_timing,
                "checker": checker,
                "difference": difference,
                "parent": parent,
            }
        )
        print(json.dumps(rows[-1], indent=2), flush=True)
    OUTPUT.write_text(
        json.dumps(
            {
                "experiment": "E1482 LAPACK panel vector width",
                "submission_sha256": EXPECTED,
                "variants": rows,
                "submission_sha256_at_finish": digest(),
                "submission_modified": False,
            },
            indent=2,
        )
        + "\n"
    )


@torch.no_grad()
def run_root(matrix, vec):
    with patched(vec, "root"):
        return ORIGINAL_ROOT(matrix)


@torch.no_grad()
def run_child(matrix, vec):
    with patched(vec, "child"):
        return ORIGINAL_CHILD(matrix)


@torch.no_grad()
def run_parent(data, vec, scope):
    with patched(vec, scope):
        return sub.custom_kernel(data)


if __name__ == "__main__":
    main()
