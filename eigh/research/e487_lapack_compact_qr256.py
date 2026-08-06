"""Compact 512x256 storage adapter for LAPACK-even root complete QR."""

from __future__ import annotations

from contextlib import contextmanager
import functools
import statistics

import torch

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


P0 = "e487_qr512x256_p0_96"
P1 = "e487_qr512x256_p1_96"
P2 = "e487_qr512x256_p2_64"


def compact_strides(source: str) -> str:
    return (
        source
        .replace("input += batch * N * N;", "input += batch * 512 * 256;")
        .replace("output += batch * N * N;", "output += batch * 512 * 256;")
        .replace("tau += batch * N;", "tau += batch * 256;")
    )


@functools.cache
def kernels():
    p0_old = '''__launch_bounds__(384, 1)
void qr2_gau_n512_p0(const float* input, float* output, float* tau, float* v_fp32, __half* v_fp16) {
  constexpr int ROWS=512, COLS=96, N=512;'''
    p0_new = f'''__launch_bounds__(384, 1)
void {P0}(const float* input, float* output, float* tau, float* v_fp32, __half* v_fp16) {{
  constexpr int ROWS=512, COLS=96, N=256;'''
    p1_old = '''__launch_bounds__(384, 1)
void qr2_gau_n512_p1(const float* input, float* output, float* tau, float* v_fp32, __half* v_fp16) {
  constexpr int ROWS=416, COLS=96, N=512;'''
    p1_new = f'''__launch_bounds__(384, 1)
void {P1}(const float* input, float* output, float* tau, float* v_fp32, __half* v_fp16) {{
  constexpr int ROWS=416, COLS=96, N=256;'''
    panel_source = sub._N512_GAU_PANEL_SOURCE
    if panel_source.count(p0_old) != 1 or panel_source.count(p1_old) != 1:
        raise RuntimeError("n512 panel headers changed")
    panel_source = compact_strides(
        panel_source.replace(p0_old, p0_new, 1).replace(p1_old, p1_new, 1)
    )
    panel_image = sub._fast_nvrtc_compile(panel_source, P0)

    active_old = '''__launch_bounds__(256, 1)
void qr2_gau_n512_active320x64(const float* input, float* output, float* tau, float* v_fp32, __half* v_fp16) {
  constexpr int ROWS=320, COLS=64, N=512;'''
    active_new = f'''__launch_bounds__(256, 1)
void {P2}(const float* input, float* output, float* tau, float* v_fp32, __half* v_fp16) {{
  constexpr int ROWS=320, COLS=64, N=256;'''
    active_source = sub._N512_GAU_ACTIVE_SOURCE
    if active_source.count(active_old) != 1:
        raise RuntimeError("n512 active header changed")
    active_source = compact_strides(
        active_source.replace(active_old, active_new, 1)
    )
    active_image = sub._fast_nvrtc_compile(active_source, P2)
    return (
        sub.CUDAKernel(panel_image, P0),
        sub.CUDAKernel(panel_image, P1),
        sub.CUDAKernel(active_image, P2),
    )


@torch.no_grad()
def compact_qr256(matrix: torch.Tensor, *, complete: bool, module=None):
    if matrix.shape[1:] != (512, 256) or not complete:
        return ORIGINAL(matrix, complete=complete, module=module)
    batch = matrix.shape[0]
    source = matrix.contiguous()
    h = torch.empty_like(source)
    tau = torch.zeros((batch, 256), device=matrix.device)
    panel_kernels = kernels()
    _, t96 = sub._n352_gau_t_kernels()
    nodes = []
    offset = 0
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("high")
    for index, width in enumerate((96, 96, 64)):
        rows = 512 - offset
        v32 = h.new_empty(batch, width, rows).transpose(1, 2)
        v16 = h.new_empty(
            batch, width, rows, dtype=torch.float16
        ).transpose(1, 2)
        panel_kernels[index].launch(
            (batch, 1, 1), ((width // 8) * 32, 1, 1),
            (
                source[:, offset:, offset:offset + width],
                h[:, offset:, offset:offset + width],
                tau[:, offset:offset + width], v32, v16,
            ),
            shared_mem=(rows * width + width) * 4 + width * 8,
        )
        raw_gram = torch.bmm(v16.mT, v16, out_dtype=torch.float32)
        if width == 64:
            gram = torch.zeros((batch, 96, 96), device=matrix.device)
            gram[:, :64, :64] = raw_gram
        else:
            gram = raw_gram
        triangular = torch.empty_like(gram)
        t96.launch(
            (batch, 1, 1), (512, 1, 1),
            (gram, tau[:, offset:offset + 96], triangular, int(tau.stride(0))),
            shared_mem=36864,
        )
        middle = gram[:, 64:, :64] @ triangular[:, :64, :64]
        torch.baddbmm(
            triangular[:, 64:, :64], triangular[:, 64:, 64:], middle,
            beta=0.0, alpha=-1.0, out=triangular[:, 64:, :64],
        )
        triangular = triangular[:, :width, :width]
        nodes.append((offset, v32, triangular))
        if offset + width < 256:
            trailing_input = source[:, offset:, offset + width:256]
            trailing_output = h[:, offset:, offset + width:256]
            transformed = triangular @ (v32.mT @ trailing_input)
            torch.baddbmm(
                trailing_input, v16, transformed.half(),
                beta=1.0, alpha=-1.0, out=trailing_output,
                out_dtype=torch.float32,
            )
        source = h
        offset += width

    q = sub._e162_batched_identity512(batch, matrix.device)
    first_replay = True
    for offset, v32, triangular in reversed(nodes):
        if offset:
            active = q[:, offset:, offset:]
            transformed = (
                triangular.mT @ v32.mT
                if first_replay
                else triangular.mT @ (v32.mT @ active)
            )
        else:
            active = q
            transformed = triangular.mT @ (v32.mT @ active)
        torch.baddbmm(
            active, v32, transformed, beta=1.0, alpha=-1.0, out=active
        )
        first_replay = False
    torch.set_float32_matmul_precision(previous)
    return q


ORIGINAL = sub.mixed_qr_active


@contextmanager
def patched():
    sub.mixed_qr_active = compact_qr256
    try:
        yield
    finally:
        sub.mixed_qr_active = ORIGINAL


def parent(data, candidate=False):
    if not candidate:
        return sub.custom_kernel(data)
    with patched():
        return sub.custom_kernel(data)


@torch.no_grad()
def main():
    data = generate_input(
        640, 512, 0, benchmark_input_seed(780001),
        "lapack_dense_even_spectrum",
    )
    parent(data); parent(data, True); torch.cuda.synchronize()
    samples = {"production": [], "compact": []}
    for repeat in range(18):
        order = ("production", "compact") if repeat % 2 == 0 else ("compact", "production")
        for name in order:
            clear_l2_cache(); begin=torch.cuda.Event(True); end=torch.cuda.Event(True)
            begin.record(); output=parent(data, name == "compact"); end.record(); end.synchronize()
            samples[name].append(begin.elapsed_time(end)); del output
    medians = {name: statistics.median(items) for name, items in samples.items()}
    for name in ("production", "compact"):
        output=parent(data,name=="compact")
        print(
            f"{name} median={medians[name]:.6f} samples={samples[name]} "
            f"check={check_implementation(data,output)}", flush=True,
        )
    print(f"speedup={medians['production']/medians['compact']:.6f}", flush=True)


if __name__ == "__main__": main()
