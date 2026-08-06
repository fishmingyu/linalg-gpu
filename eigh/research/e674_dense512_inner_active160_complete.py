"""Merge dense512 inner final CQR and complement with active complete QR."""

from __future__ import annotations

import contextlib
import functools
import hashlib
import inspect
import json
from pathlib import Path
import statistics

import torch

import submission as sub
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
EXPECTED_HASH = "abf45789e98c31ae52e17cdaeb516df02141adfb696eaede58cd35660bf98f4b"
ORIGINAL = sub._e083_split320
P0 = "e674_active160_p0_96"
P1 = "e674_active160_p1_64"


def source_hash():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


@functools.cache
def panel_kernels():
    p0_old = '''__launch_bounds__(384, 1)
void qr2_gau_n512_p0(const float* input, float* output, float* tau, float* v_fp32, __half* v_fp16) {
  constexpr int ROWS=512, COLS=96, N=512;'''
    p0_new = f'''__launch_bounds__(384, 1)
void {P0}(const float* input, float* output, float* tau, float* v_fp32, __half* v_fp16) {{
  constexpr int ROWS=320, COLS=96, N=160;'''
    source0 = sub._N512_GAU_PANEL_SOURCE
    if source0.count(p0_old) != 1:
        raise RuntimeError("p0 anchor changed")
    source0 = source0.replace(p0_old, p0_new, 1)
    source0 = source0.replace("input += batch * N * N;", "input += batch * 320 * 160;")
    source0 = source0.replace("output += batch * N * N;", "output += batch * 320 * 160;")
    source0 = source0.replace("tau += batch * N;", "tau += batch * 160;")

    p1_old = '''__launch_bounds__(256, 1)
void qr2_gau_n512_active320x64(const float* input, float* output, float* tau, float* v_fp32, __half* v_fp16) {
  constexpr int ROWS=320, COLS=64, N=512;'''
    p1_new = f'''__launch_bounds__(256, 1)
void {P1}(const float* input, float* output, float* tau, float* v_fp32, __half* v_fp16) {{
  constexpr int ROWS=224, COLS=64, N=160;'''
    source1 = sub._N512_GAU_ACTIVE_SOURCE
    if source1.count(p1_old) != 1:
        raise RuntimeError("p1 anchor changed")
    source1 = source1.replace(p1_old, p1_new, 1)
    source1 = source1.replace("input += batch * N * N;", "input += batch * 320 * 160;")
    source1 = source1.replace("output += batch * N * N;", "output += batch * 320 * 160;")
    source1 = source1.replace("tau += batch * N;", "tau += batch * 160;")
    image0 = sub._fast_nvrtc_compile(source0, P0)
    image1 = sub._fast_nvrtc_compile(source1, P1)
    return sub.CUDAKernel(image0, P0), sub.CUDAKernel(image1, P1)


@torch.no_grad()
def active160_complete(matrix):
    batch, rows, active = matrix.shape
    if (rows, active) != (320, 160) or not matrix.is_contiguous():
        raise ValueError(matrix.shape)
    source = matrix
    h = torch.empty_like(matrix)
    tau = torch.zeros((batch, active), device=matrix.device)
    t96 = sub._n352_gau_t_kernels()[1]
    t64 = sub._active352_t64_kernel()
    nodes = []
    offset = 0
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("high")
    try:
        for panel, width in zip(panel_kernels(), (96, 64)):
            panel_rows = rows - offset
            v32 = h.new_empty(batch, width, panel_rows).transpose(1, 2)
            v16 = h.new_empty(batch, width, panel_rows, dtype=torch.float16).transpose(1, 2)
            panel.launch(
                (batch, 1, 1),
                ((width // 8) * 32, 1, 1),
                (
                    source[:, offset:, offset : offset + width],
                    h[:, offset:, offset : offset + width],
                    tau[:, offset : offset + width],
                    v32,
                    v16,
                ),
                shared_mem=(panel_rows * width + width) * 4 + width * 8,
            )
            gram = torch.bmm(v16.mT, v16, out_dtype=torch.float32)
            triangular = torch.empty_like(gram)
            if width == 96:
                t96.launch(
                    (batch, 1, 1), (512, 1, 1),
                    (gram, tau[:, offset : offset + width], triangular, int(tau.stride(0))),
                    shared_mem=36864,
                )
                middle = gram[:, 64:, :64] @ triangular[:, :64, :64]
                torch.baddbmm(
                    triangular[:, 64:, :64], triangular[:, 64:, 64:], middle,
                    beta=0.0, alpha=-1.0, out=triangular[:, 64:, :64],
                )
            else:
                t64.launch(
                    (batch, 1, 1), (512, 1, 1),
                    (gram, tau[:, offset : offset + width], triangular, int(tau.stride(0))),
                    shared_mem=36864,
                )
            nodes.append((offset, v32, triangular))
            if offset + width < active:
                trailing_input = source[:, offset:, offset + width : active]
                trailing_output = h[:, offset:, offset + width : active]
                transformed = triangular @ (v32.mT @ trailing_input)
                torch.baddbmm(
                    trailing_input, v16, transformed.half(), beta=1.0, alpha=-1.0,
                    out=trailing_output, out_dtype=torch.float32,
                )
            source = h
            offset += width

        q = torch.empty((batch, rows, rows), device=matrix.device)
        total = q.numel()
        sub._e162_batched_identity512_kernel[(sub.triton.cdiv(total, 1024),)](
            q, total, N=rows, BLOCK=1024, num_warps=8, num_stages=1
        )
        first = True
        for offset, v32, triangular in reversed(nodes):
            active_q = q[:, offset:, offset:] if offset else q
            transformed = triangular.mT @ v32.mT if first and offset else triangular.mT @ (v32.mT @ active_q)
            torch.baddbmm(active_q, v32, transformed, beta=1.0, alpha=-1.0, out=active_q)
            first = False
        return q
    finally:
        torch.set_float32_matmul_precision(previous)


def candidate_source():
    source = inspect.getsource(sub._e083_split320_impl)
    source = source.replace("def _e083_split320_impl(", "def e674_split320_impl(", 1)
    old = '''    for checkpoint in range(3):
        low = low_operator @ low
        if checkpoint != 0 or not skip_first_checkpoint:
            low = orthogonalize(low)
    high = _rankdef_householder_complement(low)'''
    new = '''    for checkpoint in range(3):
        low = low_operator @ low
        if checkpoint != 0 or not skip_first_checkpoint:
            low = orthogonalize(low)
    complete = active160_complete(low.contiguous())
    low = complete[:, :, :rank]
    high = complete[:, :, rank:]'''
    if source.count(old) != 1:
        raise RuntimeError("split loop anchor changed")
    source = source.replace(old, new, 1)
    namespace = dict(sub.__dict__)
    namespace["active160_complete"] = active160_complete
    exec(compile(source, __file__, "exec"), namespace)
    return namespace["e674_split320_impl"]


CANDIDATE_IMPL = candidate_source()


def candidate(projected):
    return CANDIDATE_IMPL(projected, skip_first_checkpoint=True)


@contextlib.contextmanager
def variant(use_candidate):
    sub._e083_split320 = candidate if use_candidate else ORIGINAL
    try:
        yield
    finally:
        sub._e083_split320 = ORIGINAL


def matrix_for(global_seed=None):
    declared = 1029
    if global_seed is not None:
        declared = _combine(declared, global_seed)
    return generate_input(640, 512, 2, benchmark_input_seed(declared), "dense")


@torch.no_grad()
def parent(matrix, use_candidate):
    with variant(use_candidate):
        return sub.custom_kernel(matrix)


def elapsed(function):
    clear_l2_cache()
    begin = torch.cuda.Event(True); end = torch.cuda.Event(True)
    begin.record(); output = function(); end.record(); end.synchronize()
    value = float(begin.elapsed_time(end)); del output
    return value


def paired(matrix, pairs=32):
    old = lambda: parent(matrix, False); new = lambda: parent(matrix, True)
    old(); new(); new(); old(); torch.cuda.synchronize()
    production, trial, savings = [], [], []
    for index in range(pairs):
        order = (("old", old), ("new", new)) if index % 2 == 0 else (("new", new), ("old", old))
        row = {}
        for name, function in order:
            row[name] = elapsed(function)
        production.append(row["old"]); trial.append(row["new"])
        savings.append(row["old"] - row["new"])
    return {
        "production_ms": statistics.median(production),
        "candidate_ms": statistics.median(trial),
        "paired_saving_ms": statistics.median(savings),
        "wins": sum(value > 0 for value in savings),
        "pairs": pairs,
        "production_samples": production,
        "candidate_samples": trial,
    }


@torch.no_grad()
def main():
    if source_hash() != EXPECTED_HASH:
        raise RuntimeError(f"source drift: {source_hash()}")
    seeds = (None, 17, 5907, 99173, 20260703)
    checks = []
    for seed in seeds:
        matrix = matrix_for(seed)
        output = parent(matrix, True)
        checker = check_implementation(matrix, output)
        checks.append({"seed": seed, "checker": checker})
        print(seed, checker, flush=True)
        if not checker[0]:
            break
    timing = None
    if len(checks) == len(seeds) and all(row["checker"][0] for row in checks):
        timing = paired(matrix_for())
        print(timing, flush=True)
    result = {
        "experiment": "E674 dense512 inner active160 complete QR",
        "source_hash": EXPECTED_HASH,
        "checks": checks,
        "parent32": timing,
        "source_hash_after": source_hash(),
    }
    (ROOT / "results/e674_dense512_inner_active160_complete.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
