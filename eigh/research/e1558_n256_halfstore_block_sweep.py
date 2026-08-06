"""E1558: wider blocked-Householder sweep for the FP16-shared n256 reducer."""

from __future__ import annotations

from functools import lru_cache
import hashlib
import json
from pathlib import Path
import statistics

import torch

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "da42d225aaad45e1cb0914f76a86ce5d5c0841053d9f505cd5f50673c8128b99"
OUTPUT = ROOT / "results/e1558_n256_halfstore_block_sweep.json"
N = 256
TRI = N * (N + 1) // 2
VARIANTS = tuple((block, threads) for block in (4, 8, 16) for threads in (512, 768, 1024))


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def shared_bytes(block):
    return TRI * 2 + (2 * block * N + N + 32 + 2 * block) * 4


def source_for(block, threads):
    warps = threads // 32
    group = 4 if threads == 1024 else 2
    rows = threads // 16
    name = f"e1558_reduce256_half_b{block}_t{threads}"
    source = (
        sub._E185_N176_BLOCK4_REDUCE_SOURCE
        .replace("#include <cuda_runtime.h>", "#include <cuda_runtime.h>\n#include <cuda_fp16.h>", 1)
        .replace("constexpr int N=176,TRI=N*(N+1)/2,B=4;", f"constexpr int N=256,TRI=N*(N+1)/2,B={block};", 1)
        .replace("__launch_bounds__(768,1)", f"__launch_bounds__({threads},2)", 1)
        .replace(sub._E185_N176_BLOCK4_REDUCE_NAME, name, 1)
        .replace("float total=tid<24?scratch[tid]:0.f;", f"float total=tid<{warps}?scratch[tid]:0.f;", 1)
        .replace("total=tid<24?scratch[tid]:0.f;", f"total=tid<{warps}?scratch[tid]:0.f;", 1)
        .replace("constexpr int G=4;", f"constexpr int G={group};", 1)
        .replace("constexpr int PAIRS=16,ROWS=48;", f"constexpr int PAIRS=16,ROWS={rows};", 1)
        .replace(
            " extern __shared__ float sm[];\n float*a=sm,*V=a+TRI,*W=V+B*N,*xvec=W+B*N,*scratch=xvec+N;",
            " extern __shared__ __align__(16) unsigned char sm[];\n __half*a=(__half*)sm;\n float*V=(float*)(a+TRI),*W=V+B*N,*xvec=W+B*N,*scratch=xvec+N;",
            1,
        )
    )
    replacements = (
        ("a[row*(row+1)/2+tid]=src[row*N+tid];", "a[row*(row+1)/2+tid]=__float2half_rn(src[row*N+tid]);"),
        ("float value=a[row*(row+1)/2+col];", "float value=__half2float(a[row*(row+1)/2+col]);"),
        ("float dv=a[col*(col+1)/2+col];", "float dv=__half2float(a[col*(col+1)/2+col]);"),
        ("product=fmaf(a[rr*(rr+1)/2+cc],V[p*N+gc],product);", "product=fmaf(__half2float(a[rr*(rr+1)/2+cc]),V[p*N+gc],product);"),
        ("float value0=a[packed];", "float value0=__half2float(a[packed]);"),
        ("float value1=paired?a[packed+1]:0.f;", "float value1=paired?__half2float(a[packed+1]):0.f;"),
        ("a[packed]=value0;", "a[packed]=__float2half_rn(value0);"),
        ("if(paired)a[packed+1]=value1;", "if(paired)a[packed+1]=__float2half_rn(value1);"),
        ("eout[mid*N+N-2]=a[(N-1)*N/2+N-2];", "eout[mid*N+N-2]=__half2float(a[(N-1)*N/2+N-2]);"),
        ("dout[mid*N+N-2]=a[(N-2)*(N-1)/2+N-2];", "dout[mid*N+N-2]=__half2float(a[(N-2)*(N-1)/2+N-2]);"),
        ("dout[mid*N+N-1]=a[(N-1)*N/2+N-1];", "dout[mid*N+N-1]=__half2float(a[(N-1)*N/2+N-1]);"),
    )
    for old, new in replacements:
        if source.count(old) != 1:
            raise RuntimeError(f"anchor drift: {old}")
        source = source.replace(old, new, 1)
    return name, source


@lru_cache(None)
def kernel(block, threads):
    name, source = source_for(block, threads)
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source, name), name)


@torch.no_grad()
def reduce(leaves, block, threads):
    batch = leaves.shape[0]
    saved = torch.empty_like(leaves)
    diagonal = torch.empty((batch, N), device=leaves.device)
    off = torch.empty_like(diagonal)
    timers = torch.empty((batch, 5), device=leaves.device, dtype=torch.int64)
    kernel(block, threads).launch(
        (batch, 1, 1), (threads, 1, 1),
        (leaves, saved, diagonal, off, timers), shared_mem=shared_bytes(block),
    )
    return saved, diagonal, off


def capture():
    dense = generate_input(60, 1024, 2, benchmark_input_seed(75342), "dense")
    mixed = generate_input(640, 512, 2, benchmark_input_seed(770001), "mixed")
    captured = {}
    original_dense = sub._e507_dense1024_leaf_eigh_skip_newton
    original_mixed = sub._e208_dense1024_leaf_eigh

    def dense_wrapper(leaves):
        captured["dense"] = leaves.detach().clone()
        return original_dense(leaves)

    def mixed_wrapper(leaves, *args, **kwargs):
        captured["mixed"] = leaves.detach().clone()
        return original_mixed(leaves, *args, **kwargs)

    sub._e507_dense1024_leaf_eigh_skip_newton = dense_wrapper
    try: sub.custom_kernel(dense)
    finally: sub._e507_dense1024_leaf_eigh_skip_newton = original_dense
    sub._e208_dense1024_leaf_eigh = mixed_wrapper
    try: sub.custom_kernel(mixed)
    finally: sub._e208_dense1024_leaf_eigh = original_mixed
    torch.cuda.synchronize()
    return captured


def elapsed(fn):
    begin = torch.cuda.Event(True); end = torch.cuda.Event(True)
    begin.record(); output = fn(); end.record(); end.synchronize(); del output
    return float(begin.elapsed_time(end))


def measure(fn, repeats=24):
    for _ in range(4): fn()
    torch.cuda.synchronize()
    values = [elapsed(fn) for _ in range(repeats)]
    return {"median_ms": statistics.median(values), "samples_ms": values}


@torch.no_grad()
def leaf_check(leaves, block, threads, mixed):
    saved, diagonal, off = reduce(leaves, block, threads)
    vectors = torch.empty_like(leaves); values = torch.empty_like(diagonal); workspace = torch.empty_like(leaves)
    solve = sub._e208_solve256_kernel() if mixed else sub._e743_dense1024_solve256_kernel()
    solve.launch((leaves.shape[0], 1, 1), (256, 1, 1), (diagonal, off, vectors, values, workspace))
    vectors = sub.repair_twisted256_adjacent(vectors, values, gap_threshold=1.0e-4)
    vectors = sub._tensor_wy_backtransform_saved_(vectors, saved)
    if mixed:
        previous = torch.get_float32_matmul_precision(); torch.set_float32_matmul_precision("high")
        gram = vectors.mT @ vectors; gram.mul_(-0.5); gram.diagonal(dim1=-2, dim2=-1).add_(1.5); vectors = vectors @ gram
        torch.set_float32_matmul_precision(previous)
    return list(check_implementation(leaves, (vectors, values)))


@torch.no_grad()
def main():
    if digest() != EXPECTED: raise RuntimeError(digest())
    leaves = capture()
    rows = []
    for block, threads in VARIANTS:
        row = {
            "block": block, "threads": threads, "shared_bytes": shared_bytes(block),
            "dense_timing": measure(lambda: reduce(leaves["dense"], block, threads)),
            "mixed_timing": measure(lambda: reduce(leaves["mixed"], block, threads)),
            "dense_checker": leaf_check(leaves["dense"], block, threads, False),
            "mixed_checker": leaf_check(leaves["mixed"], block, threads, True),
        }
        rows.append(row); print(json.dumps(row), flush=True)
    result = {
        "experiment": "E1558 n256 half-shared blocked reducer sweep",
        "submission_sha256": EXPECTED,
        "captured_shapes": {key: list(value.shape) for key, value in leaves.items()},
        "rows": rows,
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__": main()
