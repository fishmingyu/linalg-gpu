"""E1506: packed row-padding sweep on the real mixed512 pooled n320 leaf."""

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
from reference import generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.bw458_n320_parallel_mgs import capture_leaf
from utils import clear_l2_cache


EXPECTED = "7f66a70980ffe2e9b3f1a4206ef12332a6d4f4634e4e49acf803babd9608a400"
OUTPUT = ROOT / "results/e1506_n320_packed_row_padding.json"
PADS = tuple(range(8))


def build(pad):
    name = f"e1506_reduce320_packed_pad{pad}"
    source = sub._e147_reduce320_source().replace(sub._E147_REDUCE320_NAME, name, 1)
    source = source.replace(
        "constexpr int N=320,TRI=N*(N+1)/2,B=4;",
        f"constexpr int N=320,PAD={pad},TRI=N*(N+1)/2+PAD*N,B=4;",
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
    return (320 * 321 // 2 + pad * 320 + 2 * 4 * 320 + 320 + 32 + 2 * 4) * 4


@torch.no_grad()
def allocate(matrix):
    values = torch.empty(matrix.shape[:-1], device=matrix.device)
    return (
        torch.empty_like(matrix), values, torch.empty_like(values),
        torch.zeros((matrix.shape[0], 5), device=matrix.device, dtype=torch.int64),
    )


@torch.no_grad()
def launch(matrix, pad, work):
    saved, diagonal, off, timers = work
    timers.zero_()
    KERNELS[pad].launch(
        (matrix.shape[0], 1, 1), (1024, 1, 1),
        (matrix, saved, diagonal, off, timers), shared_mem=shared_bytes(pad),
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
    data = generate_input(640, 512, 2, benchmark_input_seed(770001), "mixed")
    leaves = capture_leaf(data)
    if tuple(leaves.shape) != (331, 320, 320):
        raise RuntimeError(tuple(leaves.shape))
    works = {pad: allocate(leaves) for pad in PADS}
    for pad in PADS:
        for _ in range(3): launch(leaves, pad, works[pad])
    torch.cuda.synchronize()
    samples = {pad: [] for pad in PADS}
    for repeat in range(24):
        order = PADS if not repeat & 1 else tuple(reversed(PADS))
        for pad in order:
            samples[pad].append(elapsed(lambda pad=pad: launch(leaves, pad, works[pad])))
    base_work = allocate(leaves)
    def base():
        saved, diagonal, off, timers = base_work; timers.zero_()
        sub._e147_reduce320_kernel().launch(
            (leaves.shape[0], 1, 1), (1024, 1, 1),
            (leaves, saved, diagonal, off, timers), shared_mem=sub._E147_REDUCE320_SHARED_BYTES,
        )
        return saved
    for _ in range(3): base()
    base_samples = [elapsed(base) for _ in range(24)]
    medians = {pad: statistics.median(values) for pad, values in samples.items()}
    selected = min(medians, key=medians.get)
    result = {
        "experiment": "E1506 n320 packed row-padding sweep",
        "submission_sha256": digest,
        "leaf_shape": list(leaves.shape),
        "base_accessor_median_ms": statistics.median(base_samples),
        "medians_ms": {str(key): value for key, value in medians.items()},
        "samples_ms": {str(key): value for key, value in samples.items()},
        "selected_pad": selected,
        "selected_shared_bytes": shared_bytes(selected),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__": main()
