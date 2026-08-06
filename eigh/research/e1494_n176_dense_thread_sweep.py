"""E1494: CTA-size sweep on the stride-180 dense-shared n176 reducer."""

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


EXPECTED = "60029b20fd297b98d128eb3807a8ed47a74532200d25f10da413a10a9c925cbc"
OUTPUT = ROOT / "results/e1494_n176_dense_thread_sweep.json"
STRIDE = 180
THREADS = (704, 736, 768, 800, 832, 896, 960, 1024)
SHARED = (176 * STRIDE + 2 * 4 * 176 + 176 + 32 + 2 * 4) * 4


def dense_source(name):
    source = sub._E185_N176_BLOCK4_REDUCE_SOURCE
    source = source.replace(sub._E185_N176_BLOCK4_REDUCE_NAME, name, 1)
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
        source = source.replace(old, new)
    return source.replace("     int packed=gr*(gr+1)/2+gc;\n", "")


def build(threads):
    name = f"e1494_reduce176_dense_t{threads}"
    source = dense_source(name)
    source = source.replace(
        "__launch_bounds__(768,1)", f"__launch_bounds__({threads},1)", 1
    )
    source = source.replace(
        "constexpr int PAIRS=16,ROWS=48;",
        f"constexpr int PAIRS=16,ROWS={threads // 16};",
        1,
    )
    source = source.replace(
        "total=tid<24?scratch[tid]:0.f",
        f"total=tid<{threads // 32}?scratch[tid]:0.f",
    )
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source, name), name)


KERNELS = {threads: build(threads) for threads in THREADS}


@torch.no_grad()
def allocate(data):
    values = torch.empty(data.shape[:-1], device=data.device)
    return (
        torch.empty_like(data),
        values,
        torch.empty_like(values),
        torch.empty((data.shape[0], 5), device=data.device, dtype=torch.int64),
    )


@torch.no_grad()
def launch(data, threads, work):
    saved, diagonal, off, timers = work
    KERNELS[threads].launch(
        (data.shape[0], 1, 1),
        (threads, 1, 1),
        (data, saved, diagonal, off, timers),
        shared_mem=SHARED,
    )
    return saved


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


@torch.no_grad()
def main():
    digest = hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()
    if digest != EXPECTED:
        raise RuntimeError(f"source drift: {digest}")
    data = generate_input(40, 176, 1, benchmark_input_seed(423011), "dense")
    works = {threads: allocate(data) for threads in THREADS}
    for threads in THREADS:
        for _ in range(4):
            launch(data, threads, works[threads])
    torch.cuda.synchronize()
    samples = {threads: [] for threads in THREADS}
    for repeat in range(30):
        order = THREADS if not repeat & 1 else tuple(reversed(THREADS))
        for threads in order:
            samples[threads].append(
                elapsed(lambda threads=threads: launch(data, threads, works[threads]))
            )
    medians = {threads: statistics.median(values) for threads, values in samples.items()}
    selected = min(medians, key=medians.get)
    saved, diagonal, off, timers = works[selected]
    launch(data, selected, works[selected])
    vectors = torch.empty_like(data)
    values = torch.empty_like(diagonal)
    sub._e148_solve176_kernel(23, parallel_mgs=True).launch(
        (data.shape[0] * 2, 1, 1),
        (256, 1, 1),
        (saved, diagonal, off, vectors, values, timers),
        shared_mem=sub._E148_SOLVE176_SHARED_BYTES,
    )
    vectors = sub._tensor_wy_backtransform_saved_(vectors, saved)
    result = {
        "experiment": "E1494 n176 dense shared CTA-size sweep",
        "submission_sha256": digest,
        "medians_ms": {str(key): value for key, value in medians.items()},
        "samples_ms": {str(key): value for key, value in samples.items()},
        "selected_threads": selected,
        "selected_checker": list(check_implementation(data, (vectors, values))),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
