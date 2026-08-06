"""E570: compact 512x320 storage for dense512's active complete QR."""

from __future__ import annotations

import functools
import statistics

import torch

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


ORIGINAL = sub.mixed_qr_active
NAMES = ("e570_qr512x320_p0", "e570_qr512x320_p1", "e570_qr512x320_p2")


def compact_strides(source: str) -> str:
    return source.replace(
        "input += batch * N * N;", "input += batch * 512 * 320;"
    ).replace(
        "output += batch * N * N;", "output += batch * 512 * 320;"
    ).replace("tau += batch * N;", "tau += batch * 320;")


@functools.cache
def kernels():
    source = sub._N512_GAU_PANEL_SOURCE
    headers = (
        ("__launch_bounds__(384, 1)\nvoid qr2_gau_n512_p0", "__launch_bounds__(384, 1)\nvoid " + NAMES[0]),
        ("__launch_bounds__(384, 1)\nvoid qr2_gau_n512_p1", "__launch_bounds__(384, 1)\nvoid " + NAMES[1]),
        ("__launch_bounds__(512, 1)\nvoid qr2_gau_n512_p2", "__launch_bounds__(512, 1)\nvoid " + NAMES[2]),
    )
    for old, new in headers:
        if source.count(old) != 1:
            raise RuntimeError(f"panel header changed: {old}")
        source = source.replace(old, new, 1)
    source = compact_strides(source)
    # N is the row stride inside one compact batch item.
    source = source.replace(
        "constexpr int ROWS=512, COLS=96, N=512;",
        "constexpr int ROWS=512, COLS=96, N=320;", 1,
    ).replace(
        "constexpr int ROWS=416, COLS=96, N=512;",
        "constexpr int ROWS=416, COLS=96, N=320;", 1,
    ).replace(
        "constexpr int ROWS=320, COLS=128, N=512;",
        "constexpr int ROWS=320, COLS=128, N=320;", 1,
    )
    image = sub._fast_nvrtc_compile(source, NAMES[0])
    return tuple(sub.CUDAKernel(image, name) for name in NAMES)


@torch.no_grad()
def compact_qr320(matrix: torch.Tensor, *, complete: bool, module=None):
    if matrix.shape[1:] != (512, 320) or not complete or module is not None:
        return ORIGINAL(matrix, complete=complete, module=module)
    batch = matrix.shape[0]
    source = matrix.contiguous()
    h = torch.empty_like(source)
    tau = torch.zeros((batch, 320), device=matrix.device)
    panels = kernels()
    t128, t96 = sub._n352_gau_t_kernels()
    nodes = []
    offset = 0
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("high")
    try:
        for index, width in enumerate((96, 96, 128)):
            rows = 512 - offset
            v32 = h.new_empty(batch, width, rows).transpose(1, 2)
            v16 = h.new_empty(batch, width, rows, dtype=torch.float16).transpose(1, 2)
            panels[index].launch(
                (batch, 1, 1), ((width // 8) * 32, 1, 1),
                (source[:, offset:, offset:offset+width], h[:, offset:, offset:offset+width],
                 tau[:, offset:offset+width], v32, v16),
                shared_mem=(rows * width + width) * 4 + width * 8,
            )
            gram = torch.bmm(v16.mT, v16, out_dtype=torch.float32)
            triangular = torch.empty_like(gram)
            (t128 if width == 128 else t96).launch(
                ((batch * 2 if width == 128 else batch), 1, 1), (512, 1, 1),
                (gram, tau[:, offset:offset+width], triangular, int(tau.stride(0))),
                shared_mem=36864,
            )
            middle = gram[:, 64:, :64] @ triangular[:, :64, :64]
            torch.baddbmm(triangular[:, 64:, :64], triangular[:, 64:, 64:], middle,
                          beta=0.0, alpha=-1.0, out=triangular[:, 64:, :64])
            nodes.append((offset, v32, triangular))
            if offset + width < 320:
                inp = source[:, offset:, offset+width:320]
                out = h[:, offset:, offset+width:320]
                transformed = triangular @ (v32.mT @ inp)
                torch.baddbmm(inp, v16, transformed.half(), beta=1.0, alpha=-1.0,
                              out=out, out_dtype=torch.float32)
            source = h
            offset += width
        q = sub._e162_batched_identity512(batch, matrix.device)
        first = True
        for offset, v32, triangular in reversed(nodes):
            active = q[:, offset:, offset:] if offset else q
            transformed = (
                triangular.mT @ v32.mT
                if first and offset
                else triangular.mT @ (v32.mT @ active)
            )
            torch.baddbmm(active, v32, transformed, beta=1.0, alpha=-1.0, out=active)
            first = False
        return q
    finally:
        torch.set_float32_matmul_precision(previous)


@torch.no_grad()
def parent(data, candidate=False):
    if not candidate:
        return sub.custom_kernel(data)
    original = sub.mixed_qr_active
    sub.mixed_qr_active = compact_qr320
    try:
        return sub.custom_kernel(data)
    finally:
        sub.mixed_qr_active = original


@torch.no_grad()
def main():
    data=generate_input(640,512,2,benchmark_input_seed(1029),"dense")
    funcs={"production":lambda:parent(data),"compact":lambda:parent(data,True)}
    for fn in funcs.values():fn()
    torch.cuda.synchronize();samples={k:[] for k in funcs};outputs={};deltas=[]
    for pair in range(24):
        order=("production","compact") if pair%2==0 else ("compact","production");local={}
        for name in order:
            clear_l2_cache();a=torch.cuda.Event(True);b=torch.cuda.Event(True);a.record();outputs[name]=funcs[name]();b.record();b.synchronize();local[name]=a.elapsed_time(b);samples[name].append(local[name])
        deltas.append(local["compact"]-local["production"])
    for name in funcs:
        print(name,statistics.median(samples[name]),samples[name],check_implementation(data,outputs[name]),flush=True)
    print("delta",statistics.median(deltas),"faster",sum(x<0 for x in deltas),flush=True)


if __name__=="__main__":main()
