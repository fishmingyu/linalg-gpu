"""E1505: packed-triangle row padding sweep before scaling to n320."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import statistics
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


EXPECTED = "7f66a70980ffe2e9b3f1a4206ef12332a6d4f4634e4e49acf803babd9608a400"
OUTPUT = ROOT / "results/e1505_n176_packed_row_padding.json"
PADS = tuple(range(17))


def build(pad):
    name = f"e1505_reduce176_packed_pad{pad}"
    source = sub._E185_N176_BLOCK4_REDUCE_SOURCE
    source = source.replace(sub._E185_N176_BLOCK4_REDUCE_NAME, name, 1)
    source = source.replace(
        "constexpr int N=176,TRI=N*(N+1)/2,B=4;",
        f"constexpr int N=176,PAD={pad},TRI=N*(N+1)/2+PAD*N,B=4;",
        1,
    )
    replacements = {
        "a[row*(row+1)/2+tid]": "a[row*(row+1)/2+PAD*row+tid]",
        "a[row*(row+1)/2+col]": "a[row*(row+1)/2+PAD*row+col]",
        "a[col*(col+1)/2+col]": "a[col*(col+1)/2+PAD*col+col]",
        "a[rr*(rr+1)/2+cc]": "a[rr*(rr+1)/2+PAD*rr+cc]",
        "int packed=gr*(gr+1)/2+gc;": "int packed=gr*(gr+1)/2+PAD*gr+gc;",
        "a[(N-1)*N/2+N-2]": "a[(N-1)*N/2+PAD*(N-1)+N-2]",
        "a[(N-2)*(N-1)/2+N-2]": "a[(N-2)*(N-1)/2+PAD*(N-2)+N-2]",
        "a[(N-1)*N/2+N-1]": "a[(N-1)*N/2+PAD*(N-1)+N-1]",
    }
    for old, new in replacements.items():
        if old not in source:
            raise RuntimeError(f"missing anchor: {old}")
        source = source.replace(old, new)
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source, name), name)


KERNELS = {pad: build(pad) for pad in PADS}


def shared_bytes(pad):
    return (176 * 177 // 2 + pad * 176 + 2 * 4 * 176 + 176 + 32 + 2 * 4) * 4


@torch.no_grad()
def allocate(data):
    values = torch.empty(data.shape[:-1], device=data.device)
    return (
        torch.empty_like(data), values, torch.empty_like(values),
        torch.empty((data.shape[0], 5), device=data.device, dtype=torch.int64),
    )


@torch.no_grad()
def launch(data, pad, work):
    saved, diagonal, off, timers = work
    KERNELS[pad].launch(
        (data.shape[0], 1, 1), (768, 1, 1),
        (data, saved, diagonal, off, timers), shared_mem=shared_bytes(pad),
    )
    return saved


def elapsed(function):
    clear_l2_cache()
    begin = torch.cuda.Event(enable_timing=True); end = torch.cuda.Event(enable_timing=True)
    begin.record(); output = function(); end.record(); end.synchronize()
    value = float(begin.elapsed_time(end)); del output
    return value


@torch.no_grad()
def main():
    digest = hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()
    if digest != EXPECTED: raise RuntimeError(f"source drift: {digest}")
    data = generate_input(40, 176, 1, benchmark_input_seed(423011), "dense")
    works = {pad: allocate(data) for pad in PADS}
    for pad in PADS:
        for _ in range(3): launch(data, pad, works[pad])
    torch.cuda.synchronize()
    samples = {pad: [] for pad in PADS}
    for repeat in range(24):
        order = PADS if not repeat & 1 else tuple(reversed(PADS))
        for pad in order:
            samples[pad].append(elapsed(lambda pad=pad: launch(data, pad, works[pad])))
    medians = {pad: statistics.median(values) for pad, values in samples.items()}
    selected = min(medians, key=medians.get)
    saved, diagonal, off, timers = works[selected]
    launch(data, selected, works[selected])
    vectors = torch.empty_like(data); values = torch.empty_like(diagonal)
    sub._e148_solve176_kernel(23, parallel_mgs=True).launch(
        (data.shape[0] * 2, 1, 1), (256, 1, 1),
        (saved, diagonal, off, vectors, values, timers),
        shared_mem=sub._E148_SOLVE176_SHARED_BYTES,
    )
    vectors = sub._tensor_wy_backtransform_saved_(vectors, saved)
    production_samples = [elapsed(lambda: sub._e185_fast_n176_eigh(data)) for _ in range(24)]
    result = {
        "experiment": "E1505 n176 packed row-padding sweep",
        "submission_sha256": digest,
        "medians_ms": {str(key): value for key, value in medians.items()},
        "samples_ms": {str(key): value for key, value in samples.items()},
        "selected_pad": selected,
        "selected_shared_bytes": shared_bytes(selected),
        "selected_checker": list(check_implementation(data, (vectors, values))),
        "production_fast_parent_median_ms": statistics.median(production_samples),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__": main()
