"""Drop-in research wrapper for the selected stride-180 n176 reducer."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "_e1499_base_submission", ROOT / "submission.py"
)
if SPEC is None or SPEC.loader is None:
    raise ImportError("could not load baseline submission")
sub = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = sub
SPEC.loader.exec_module(sub)


def build():
    name = "e1499_reduce176_dense_s180"
    source = sub._E185_N176_BLOCK4_REDUCE_SOURCE
    source = source.replace(sub._E185_N176_BLOCK4_REDUCE_NAME, name, 1)
    source = source.replace(
        "constexpr int N=176,TRI=N*(N+1)/2,B=4;",
        "constexpr int N=176,STRIDE=180,TRI=N*STRIDE,B=4;",
        1,
    )
    source = source.replace(
        " for(int row=0;row<N;++row)if(tid<=row)\n"
        "   a[row*(row+1)/2+tid]=src[row*N+tid];",
        " for(int index=tid;index<N*N;index+=blockDim.x){\n"
        "   int row=index/N,col=index-row*N;\n"
        "   if(col<=row)a[row*STRIDE+col]=src[index];\n"
        " }",
        1,
    )
    replacements = {
        "a[row*(row+1)/2+col]": "a[row*STRIDE+col]",
        "a[col*(col+1)/2+col]": "a[col*STRIDE+col]",
        "a[rr*(rr+1)/2+cc]": "a[rr*STRIDE+cc]",
        "a[packed]": "a[gr*STRIDE+gc]",
        "a[packed+1]": "a[gr*STRIDE+gc+1]",
        "a[(N-1)*N/2+N-2]": "a[(N-1)*STRIDE+N-2]",
        "a[(N-2)*(N-1)/2+N-2]": "a[(N-2)*STRIDE+N-2]",
        "a[(N-1)*N/2+N-1]": "a[(N-1)*STRIDE+N-1]",
    }
    for old, new in replacements.items():
        source = source.replace(old, new)
    source = source.replace("     int packed=gr*(gr+1)/2+gc;\n", "")
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source, name), name)


REDUCE = build()
SHARED = (176 * 180 + 2 * 4 * 176 + 176 + 32 + 2 * 4) * 4


@torch.no_grad()
def n176(data):
    batch = data.shape[0]
    vectors = torch.empty_like(data)
    values = torch.empty(data.shape[:-1], device=data.device)
    saved = torch.empty_like(data)
    diagonal = torch.empty_like(values)
    off = torch.empty_like(values)
    timers = torch.empty((batch, 5), device=data.device, dtype=torch.int64)
    REDUCE.launch(
        (batch, 1, 1),
        (768, 1, 1),
        (data, saved, diagonal, off, timers),
        shared_mem=SHARED,
    )
    sub._e148_solve176_kernel(23, parallel_mgs=True).launch(
        (batch * 2, 1, 1),
        (256, 1, 1),
        (saved, diagonal, off, vectors, values, timers),
        shared_mem=sub._E148_SOLVE176_SHARED_BYTES,
    )
    safe = torch.empty((), device=data.device, dtype=torch.bool)
    sub._e185_n176_output_guard_kernel().launch(
        (1, 1, 1), (32, 1, 1), (values, safe, batch)
    )
    vectors = sub._tensor_wy_backtransform_saved_(vectors, saved)
    if bool(safe.item()):
        return vectors, values
    return sub._direct_n176_guarded_eigh(data)


@torch.no_grad()
def custom_kernel(data):
    if data.shape[-1] == 176:
        return n176(data)
    return sub.custom_kernel(data)
