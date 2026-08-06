"""E1504: padded dense-shared sweep on real nearrank n192 leaves."""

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
OUTPUT = ROOT / "results/e1504_n192_dense_shared_sweep.json"
STRIDES = (192, 193, 194, 195, 196, 197, 200, 204)


def build(stride):
    name = f"e1504_reduce192_dense_s{stride}"
    source = (
        sub._E185_N176_BLOCK4_REDUCE_SOURCE
        .replace(
            "constexpr int N=176,TRI=N*(N+1)/2,B=4;",
            "constexpr int N=192,TRI=N*(N+1)/2,B=2;",
        )
        .replace(sub._E185_N176_BLOCK4_REDUCE_NAME, name)
        .replace("__launch_bounds__(768,1)", "__launch_bounds__(384,1)")
        .replace("total=tid<24?scratch[tid]:0.f", "total=tid<12?scratch[tid]:0.f")
        .replace("constexpr int G=4;", "constexpr int G=2;")
        .replace("constexpr int PAIRS=16,ROWS=48;", "constexpr int PAIRS=16,ROWS=24;")
    )
    source = source.replace(
        "constexpr int N=192,TRI=N*(N+1)/2,B=2;",
        f"constexpr int N=192,STRIDE={stride},TRI=N*STRIDE,B=2;",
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
    entry = " int mid=blockIdx.x,tid=threadIdx.x,warp=tid>>5,lane=tid&31;"
    source = source.replace(
        entry,
        entry + '\n if(tid==0) asm volatile("griddepcontrol.launch_dependents;":::);',
        1,
    )
    tail = """  timers[mid*5+1]=clock64();
 }
}"""
    ready = """  timers[mid*5+1]=clock64();
 }
 __threadfence();
 __syncthreads();
 if(tid==0) timers[mid*5+4]=1ULL;
}"""
    if source.count(tail) != 1:
        raise RuntimeError("n192 tail anchor changed")
    source = source.replace(tail, ready, 1)
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source, name), name)


KERNELS = {stride: build(stride) for stride in STRIDES}


def shared_bytes(stride):
    return (192 * stride + 2 * 2 * 192 + 192 + 32 + 2 * 2) * 4


@torch.no_grad()
def capture_leaf():
    data = generate_input(60, 1024, 0, benchmark_input_seed(770005), "nearrank")
    original = sub._e842_direct_n192_eigh
    captured = []

    def wrapped(matrix, **kwargs):
        captured.append(matrix.detach().clone())
        return original(matrix, **kwargs)

    sub._e842_direct_n192_eigh = wrapped
    try:
        output = sub.custom_kernel(data)
        torch.cuda.synchronize()
    finally:
        sub._e842_direct_n192_eigh = original
    if len(captured) != 1 or captured[0].shape[-1] != 192:
        raise RuntimeError(f"unexpected captures: {[tuple(x.shape) for x in captured]}")
    return data, output, captured[0]


@torch.no_grad()
def allocate(matrix):
    values = torch.empty(matrix.shape[:-1], device=matrix.device)
    return (
        torch.empty_like(matrix), values, torch.empty_like(values),
        torch.zeros((matrix.shape[0], 5), device=matrix.device, dtype=torch.int64),
    )


@torch.no_grad()
def launch(matrix, stride, work):
    saved, diagonal, off, timers = work
    timers.zero_()
    KERNELS[stride].launch(
        (matrix.shape[0], 1, 1), (384, 1, 1),
        (matrix, saved, diagonal, off, timers), shared_mem=shared_bytes(stride),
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
    data, parent_output, leaf = capture_leaf()
    works = {stride: allocate(leaf) for stride in STRIDES}
    for stride in STRIDES:
        for _ in range(3): launch(leaf, stride, works[stride])
    torch.cuda.synchronize()
    samples = {stride: [] for stride in STRIDES}
    for repeat in range(24):
        order = STRIDES if not repeat & 1 else tuple(reversed(STRIDES))
        for stride in order:
            samples[stride].append(elapsed(lambda stride=stride: launch(leaf, stride, works[stride])))
    base_work = allocate(leaf)
    def base():
        saved, diagonal, off, timers = base_work; timers.zero_()
        sub._e842_reduce192_kernel().launch(
            (leaf.shape[0], 1, 1), (384, 1, 1),
            (leaf, saved, diagonal, off, timers), shared_mem=sub._E842_REDUCE192_SHARED,
        )
        return saved
    for _ in range(3): base()
    base_samples = [elapsed(base) for _ in range(24)]
    medians = {str(stride): statistics.median(values) for stride, values in samples.items()}
    selected = min(STRIDES, key=lambda stride: medians[str(stride)])
    saved, diagonal, off, timers = works[selected]
    launch(leaf, selected, works[selected])
    vectors = torch.empty_like(leaf); values = torch.empty_like(diagonal)
    sub._e842_solve192_kernel().launch_pdl(
        (leaf.shape[0] * 2, 1, 1), (256, 1, 1),
        (saved, diagonal, off, vectors, values, timers), shared_mem=sub._E842_SOLVE192_SHARED,
    )
    vectors = sub._tensor_wy_backtransform_saved_(vectors, saved, use_tf32=True)
    result = {
        "experiment": "E1504 n192 dense-shared stride sweep",
        "submission_sha256": digest,
        "captured_leaf_shape": list(leaf.shape),
        "parent_checker": list(check_implementation(data, parent_output)),
        "base_median_ms": statistics.median(base_samples),
        "candidate_medians_ms": medians,
        "selected_stride": selected,
        "selected_shared_bytes": shared_bytes(selected),
        "selected_leaf_checker": list(check_implementation(leaf, (vectors, values))),
        "samples_ms": {str(key): value for key, value in samples.items()},
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__": main()
