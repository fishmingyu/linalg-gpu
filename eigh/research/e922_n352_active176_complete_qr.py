"""E922: true n352x176 complete QR for the low-only spectral split."""

from __future__ import annotations

from contextlib import contextmanager
from functools import cache
import hashlib
import inspect
import json
from pathlib import Path
import statistics
import sys

import torch
import triton


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import submission as sub
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


EXPECTED_HASH = "fbf457500c805c75d9ad6251e1573bb9b10470935c976fe034e3a6f507d75c39"
ORIGINAL_SPLIT = sub._e202_n352_low_only_split
ROTATIONS = (17, 5907, 99173, 20260703, 271828, 314159)
P0_NAME = "e922_qr352x176_p96"
P1_NAME = "e922_qr352x176_p80"


@cache
def panel_kernels():
    p0_old = '''__launch_bounds__(384, 1)
void qr2_gau_n512_p0(const float* input, float* output, float* tau, float* v_fp32, __half* v_fp16) {
  constexpr int ROWS=512, COLS=96, N=512;'''
    p0_new = f'''__launch_bounds__(384, 1)
void {P0_NAME}(const float* input, float* output, float* tau, float* v_fp32, __half* v_fp16) {{
  constexpr int ROWS=352, COLS=96, N=176;'''
    p1_old = '''__launch_bounds__(384, 1)
void qr2_gau_n512_p1(const float* input, float* output, float* tau, float* v_fp32, __half* v_fp16) {
  constexpr int ROWS=416, COLS=96, N=512;'''
    p1_new = f'''__launch_bounds__(320, 1)
void {P1_NAME}(const float* input, float* output, float* tau, float* v_fp32, __half* v_fp16) {{
  constexpr int ROWS=256, COLS=80, N=176;'''
    source = sub._N512_GAU_PANEL_SOURCE
    if source.count(p0_old) != 1 or source.count(p1_old) != 1:
        raise RuntimeError("n512 panel source drift")
    source = (
        source.replace(p0_old, p0_new, 1)
        .replace(p1_old, p1_new, 1)
        .replace("input += batch * N * N;", "input += batch * 352 * 176;")
        .replace("output += batch * N * N;", "output += batch * 352 * 176;")
        .replace("tau += batch * N;", "tau += batch * 192;")
    )
    image = sub._fast_nvrtc_compile(source, P0_NAME)
    return sub.CUDAKernel(image, P0_NAME), sub.CUDAKernel(image, P1_NAME)


@torch.no_grad()
def complete_qr352x176(seed):
    batch, n, active = seed.shape
    if (n, active) != (352, 176) or not seed.is_contiguous():
        raise ValueError("expected contiguous [batch,352,176]")
    h = torch.empty_like(seed)
    tau = torch.zeros((batch, 192), device=seed.device)
    panels = panel_kernels()
    _, t96 = sub._n352_gau_t_kernels()
    source = seed
    offset = 0
    nodes = []
    for panel_index, width in enumerate((96, 80)):
        rows = n - offset
        v32 = h.new_empty(batch, width, rows).transpose(1, 2)
        v16 = h.new_empty(batch, width, rows, dtype=torch.float16).transpose(1, 2)
        panels[panel_index].launch(
            (batch, 1, 1),
            ((width // 8) * 32, 1, 1),
            (
                source[:, offset:, offset : offset + width],
                h[:, offset:, offset : offset + width],
                tau[:, offset : offset + width],
                v32,
                v16,
            ),
            shared_mem=(rows * width + width) * 4 + width * 8,
        )
        raw_gram = torch.bmm(v16.mT, v16, out_dtype=torch.float32)
        if width == 96:
            gram = raw_gram
        else:
            gram = torch.zeros((batch, 96, 96), device=seed.device)
            gram[:, :width, :width] = raw_gram
        triangular = torch.empty_like(gram)
        t96.launch(
            (batch, 1, 1),
            (512, 1, 1),
            (gram, tau[:, offset : offset + 96], triangular, int(tau.stride(0))),
            shared_mem=36864,
        )
        middle = gram[:, 64:, :64] @ triangular[:, :64, :64]
        torch.baddbmm(
            triangular[:, 64:, :64],
            triangular[:, 64:, 64:],
            middle,
            beta=0.0,
            alpha=-1.0,
            out=triangular[:, 64:, :64],
        )
        triangular = triangular[:, :width, :width]
        nodes.append((offset, v32, triangular))
        if offset + width < active:
            trailing_input = source[:, offset:, offset + width : active]
            trailing_output = h[:, offset:, offset + width : active]
            transformed = triangular @ (v32.mT @ trailing_input)
            torch.baddbmm(
                trailing_input,
                v16,
                transformed.half(),
                beta=1.0,
                alpha=-1.0,
                out=trailing_output,
                out_dtype=torch.float32,
            )
        source = h
        offset += width

    q = torch.empty((batch, 352, 352), device=seed.device)
    total = q.numel()
    sub._e162_batched_identity512_kernel[(triton.cdiv(total, 1024),)](
        q,
        total,
        N=352,
        BLOCK=1024,
        num_warps=8,
        num_stages=1,
    )
    for offset, panel, triangular in reversed(nodes):
        if offset:
            active_q = q[:, offset:, offset:]
            transformed = triangular.mT @ panel.mT
        else:
            active_q = q
            transformed = triangular.mT @ (panel.mT @ active_q)
        torch.baddbmm(
            active_q,
            panel,
            transformed,
            beta=1.0,
            alpha=-1.0,
            out=active_q,
        )
    return q


def build_split():
    source = inspect.getsource(ORIGINAL_SPLIT).replace(
        "def _e202_n352_low_only_split(", "def e922_n352_low_only_split(", 1
    )
    old = '''    low = operator[:, :, :rank].contiguous()
    low = _e202_n352_cqr176(low)
    low = operator @ low
    low = _e202_n352_cqr176(low)

    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    high = eye[:, :, rank:] - low @ low[:, rank:, :].mT
    # A second projection is required for rotation-robust cross-block
    # separation.  Omitting it saved one skinny GEMM but produced rare
    # 220--240 scaled eigen residuals outside the checker gate.
    high = torch.baddbmm(
        high, low, low.mT @ high, beta=1.0, alpha=-1.0
    )
    torch.set_float32_matmul_precision("high")
    high = _e202_n352_cqr176(high)
    basis = torch.cat((low, high), dim=-1)
    transformed = basis.mT @ data @ basis
'''
    new = '''    low = operator[:, :, :rank].contiguous()
    low = _e202_n352_cqr176(low)
    low = operator @ low
    basis = complete_qr352x176(low.contiguous())

    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("high")
    transformed = basis.mT @ data @ basis
'''
    if source.count(old) != 1:
        raise RuntimeError("split source drift")
    namespace = dict(sub.__dict__)
    namespace["complete_qr352x176"] = complete_qr352x176
    exec(compile(source.replace(old, new, 1), __file__, "exec"), namespace)
    return namespace["e922_n352_low_only_split"]


CANDIDATE_SPLIT = build_split()


@contextmanager
def patched(candidate):
    sub._e202_n352_low_only_split = CANDIDATE_SPLIT if candidate else ORIGINAL_SPLIT
    try:
        yield
    finally:
        sub._e202_n352_low_only_split = ORIGINAL_SPLIT


def data_for(rotation=None):
    declared = 123456 if rotation is None else _combine(123456, rotation)
    return generate_input(40, 352, 1, benchmark_input_seed(declared))


def parent(data, candidate):
    with patched(candidate):
        return sub.custom_kernel(data)


def elapsed(function):
    clear_l2_cache()
    begin, end = torch.cuda.Event(True), torch.cuda.Event(True)
    begin.record(); output = function(); end.record(); end.synchronize()
    value = float(begin.elapsed_time(end)); del output
    return value


@torch.no_grad()
def main():
    digest = hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()
    if digest != EXPECTED_HASH:
        raise RuntimeError(f"source drift: {digest}")
    checks = []
    for rotation in (None, *ROTATIONS):
        data = data_for(rotation)
        output = parent(data, True)
        torch.cuda.synchronize()
        checker = check_implementation(data, output)
        checks.append({"rotation": rotation, "checker": list(checker)})
        print(rotation, checker, flush=True)
        if not checker[0]:
            break
    timing = None
    if len(checks) == 7 and all(row["checker"][0] for row in checks):
        data = data_for()
        parent(data, False); parent(data, True); torch.cuda.synchronize()
        samples = {False: [], True: []}; savings = []
        for pair in range(32):
            order = (False, True) if pair % 2 == 0 else (True, False)
            row = {}
            for candidate in order:
                row[candidate] = elapsed(lambda candidate=candidate: parent(data, candidate))
                samples[candidate].append(row[candidate])
            savings.append(row[False] - row[True])
        timing = {
            "median_ms": {str(k): statistics.median(v) for k, v in samples.items()},
            "median_paired_saving_ms": statistics.median(savings),
            "wins": sum(value > 0 for value in savings),
            "samples_ms": {str(k): v for k, v in samples.items()},
            "savings_ms": savings,
        }
        print(timing, flush=True)
    result = {
        "experiment": "E922 n352 active176 complete QR",
        "submission_sha256": digest,
        "checks": checks,
        "timing": timing,
    }
    path = ROOT / "results/e922_n352_active176_complete_qr_fbf45750.json"
    path.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
