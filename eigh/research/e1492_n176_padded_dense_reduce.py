"""E1492: bank-conflict audit with padded dense shared storage for n176."""

from __future__ import annotations

import contextlib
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


EXPECTED = "60029b20fd297b98d128eb3807a8ed47a74532200d25f10da413a10a9c925cbc"
OUTPUT = ROOT / "results/e1492_n176_padded_dense_reduce.json"
NAME = "e1492_reduce176_padded177"
STRIDE = 177
SHARED = (176 * STRIDE + 2 * 4 * 176 + 176 + 32 + 2 * 4) * 4


def build():
    source = sub._E185_N176_BLOCK4_REDUCE_SOURCE
    source = source.replace(sub._E185_N176_BLOCK4_REDUCE_NAME, NAME, 1)
    source = source.replace(
        "constexpr int N=176,TRI=N*(N+1)/2,B=4;",
        f"constexpr int N=176,STRIDE={STRIDE},TRI=N*STRIDE,B=4;",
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
        if old not in source:
            raise RuntimeError(f"missing source anchor: {old}")
        source = source.replace(old, new)
    # The packed ordinal is now unused after the address rewrite.
    source = source.replace("     int packed=gr*(gr+1)/2+gc;\n", "")
    image = sub._fast_nvrtc_compile(source, NAME)
    return sub.CUDAKernel(image, NAME)


KERNEL = build()


@torch.no_grad()
def launch(data, work):
    saved, diagonal, off, timers = work
    KERNEL.launch(
        (data.shape[0], 1, 1),
        (768, 1, 1),
        (data, saved, diagonal, off, timers),
        shared_mem=SHARED,
    )
    return saved


@torch.no_grad()
def candidate(data):
    batch = data.shape[0]
    vectors = torch.empty_like(data)
    values = torch.empty(data.shape[:-1], device=data.device)
    saved = torch.empty_like(data)
    diagonal = torch.empty_like(values)
    off = torch.empty_like(values)
    timers = torch.empty((batch, 5), device=data.device, dtype=torch.int64)
    KERNEL.launch(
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
    if not bool(safe.item()):
        return sub._direct_n176_guarded_eigh(data)
    return vectors, values


def elapsed(function):
    clear_l2_cache()
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    begin.record()
    output = function()
    end.record()
    end.synchronize()
    value = float(begin.elapsed_time(end))
    del output
    return value


def paired(functions, pairs=40):
    for function in functions.values():
        for _ in range(4):
            function()
    torch.cuda.synchronize()
    samples = {name: [] for name in functions}
    savings = []
    names = tuple(functions)
    for repeat in range(pairs):
        order = names if not repeat & 1 else tuple(reversed(names))
        row = {name: elapsed(functions[name]) for name in order}
        for name in names:
            samples[name].append(row[name])
        savings.append(row[names[0]] - row[names[1]])
    return {
        "medians_ms": {
            name: statistics.median(values) for name, values in samples.items()
        },
        "paired_saving_ms": statistics.median(savings),
        "wins": sum(value > 0 for value in savings),
        "pairs": pairs,
        "samples_ms": samples,
        "savings_ms": savings,
    }


@torch.no_grad()
def main():
    digest = hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()
    if digest != EXPECTED:
        raise RuntimeError(f"source drift: {digest}")
    data = generate_input(40, 176, 1, benchmark_input_seed(423011), "dense")
    base_work = (
        torch.empty_like(data),
        torch.empty(data.shape[:-1], device=data.device),
        torch.empty(data.shape[:-1], device=data.device),
        torch.empty((40, 5), device=data.device, dtype=torch.int64),
    )
    new_work = tuple(torch.empty_like(item) for item in base_work)

    def base_reduce():
        saved, diagonal, off, timers = base_work
        sub._e185_reduce176_block4_kernel().launch(
            (40, 1, 1),
            (768, 1, 1),
            (data, saved, diagonal, off, timers),
            shared_mem=sub._E185_N176_BLOCK4_SHARED_BYTES,
        )
        return saved

    base_reduce()
    launch(data, new_work)
    torch.cuda.synchronize()
    equality = {
        "saved_max_abs": float((base_work[0] - new_work[0]).abs().amax()),
        "diagonal_max_abs": float((base_work[1] - new_work[1]).abs().amax()),
        "off_max_abs": float((base_work[2] - new_work[2]).abs().amax()),
    }
    output = candidate(data)
    result = {
        "experiment": "E1492 n176 padded dense shared reduction",
        "submission_sha256": digest,
        "shared_bytes": SHARED,
        "equality": equality,
        "checker": list(check_implementation(data, output)),
        "reduce": paired({"base": base_reduce, "candidate": lambda: launch(data, new_work)}),
        "parent": paired({"base": lambda: sub.custom_kernel(data), "candidate": lambda: candidate(data)}),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
