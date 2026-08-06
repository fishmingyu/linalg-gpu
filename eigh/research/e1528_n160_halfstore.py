"""E1528: FP16 shared working triangle for the dense512 n160 leaf reducer."""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import statistics

import torch

import submission as sub
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "dc3facc1e5d6b14761c3f8bced2540b43970f2429eaf3795ea628fa0d26f27b4"
OUTPUT = ROOT / "results/e1528_n160_halfstore.json"
NAME = "e1528_reduce160_halfstore_b2"
ORIGINAL = sub._e107_eigh160
N = 160
B = 2
TRI = N * (N + 1) // 2
SHARED = TRI * 2 + (2 * B * N + N + 32 + 2 * B) * 4


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def candidate_source():
    source = (
        sub._E185_N176_BLOCK4_REDUCE_SOURCE
        .replace("#include <cuda_runtime.h>",
                 "#include <cuda_runtime.h>\n#include <cuda_fp16.h>", 1)
        .replace("constexpr int N=176,TRI=N*(N+1)/2,B=4;",
                 "constexpr int N=160,TRI=N*(N+1)/2,B=2;", 1)
        .replace(sub._E185_N176_BLOCK4_REDUCE_NAME, NAME, 1)
        .replace("__launch_bounds__(768,1)", "__launch_bounds__(320,3)", 1)
        .replace("total=tid<24?scratch[tid]:0.f",
                 "total=tid<10?scratch[tid]:0.f")
        .replace("constexpr int G=4;", "constexpr int G=2;", 1)
        .replace("constexpr int PAIRS=16,ROWS=48;",
                 "constexpr int PAIRS=16,ROWS=20;", 1)
        .replace(
            " extern __shared__ float sm[];\n float*a=sm,*V=a+TRI,*W=V+B*N,*xvec=W+B*N,*scratch=xvec+N;",
            " extern __shared__ __align__(16) unsigned char sm[];\n"
            " __half*a=(__half*)sm;\n"
            " float*V=(float*)(a+TRI),*W=V+B*N,*xvec=W+B*N,*scratch=xvec+N;",
            1,
        )
    )
    replacements = (
        ("a[row*(row+1)/2+tid]=src[row*N+tid];",
         "a[row*(row+1)/2+tid]=__float2half_rn(src[row*N+tid]);"),
        ("float value=a[row*(row+1)/2+col];",
         "float value=__half2float(a[row*(row+1)/2+col]);"),
        ("float dv=a[col*(col+1)/2+col];",
         "float dv=__half2float(a[col*(col+1)/2+col]);"),
        ("product=fmaf(a[rr*(rr+1)/2+cc],V[p*N+gc],product);",
         "product=fmaf(__half2float(a[rr*(rr+1)/2+cc]),V[p*N+gc],product);"),
        ("float value0=a[packed];",
         "float value0=__half2float(a[packed]);"),
        ("float value1=paired?a[packed+1]:0.f;",
         "float value1=paired?__half2float(a[packed+1]):0.f;"),
        ("a[packed]=value0;", "a[packed]=__float2half_rn(value0);"),
        ("if(paired)a[packed+1]=value1;",
         "if(paired)a[packed+1]=__float2half_rn(value1);"),
        ("eout[mid*N+N-2]=a[(N-1)*N/2+N-2];",
         "eout[mid*N+N-2]=__half2float(a[(N-1)*N/2+N-2]);"),
        ("dout[mid*N+N-2]=a[(N-2)*(N-1)/2+N-2];",
         "dout[mid*N+N-2]=__half2float(a[(N-2)*(N-1)/2+N-2]);"),
        ("dout[mid*N+N-1]=a[(N-1)*N/2+N-1];",
         "dout[mid*N+N-1]=__half2float(a[(N-1)*N/2+N-1]);"),
    )
    for old, new in replacements:
        if old not in source:
            raise RuntimeError(f"missing reducer anchor: {old}")
        source = source.replace(old, new, 1)
    entry = " int mid=blockIdx.x,tid=threadIdx.x,warp=tid>>5,lane=tid&31;"
    source = source.replace(
        entry, entry + '\n if(tid==0) asm volatile("griddepcontrol.launch_dependents;":::);', 1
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
        raise RuntimeError("reducer tail anchor changed")
    return source.replace(tail, ready, 1)


_KERNEL = None


def kernel():
    global _KERNEL
    if _KERNEL is None:
        _KERNEL = sub.CUDAKernel(sub._fast_nvrtc_compile(candidate_source(), NAME), NAME)
    return _KERNEL


@torch.no_grad()
def candidate(data):
    batch = data.shape[0]
    vectors = torch.empty_like(data)
    values = torch.empty(data.shape[:-1], device=data.device)
    saved = torch.empty_like(data)
    timers = torch.zeros((batch, 5), device=data.device, dtype=torch.int64)
    diagonal = torch.empty_like(values)
    off_diagonal = torch.empty_like(values)
    kernel().launch(
        (batch, 1, 1), (320, 1, 1),
        (data, saved, diagonal, off_diagonal, timers), shared_mem=SHARED,
    )
    sub._e107_solve160_kernel().launch_pdl(
        (batch * 2, 1, 1), (384, 1, 1),
        (saved, diagonal, off_diagonal, vectors, values, timers),
        shared_mem=56 * 1024,
    )
    return sub._tensor_wy_backtransform_saved_(vectors, saved, use_tf32=True), values


@contextmanager
def patched(enabled):
    sub._e107_eigh160 = candidate if enabled else ORIGINAL
    try:
        yield
    finally:
        sub._e107_eigh160 = ORIGINAL


def parent(data, enabled):
    with patched(enabled):
        return sub.custom_kernel(data)


def elapsed(fn):
    begin, end = torch.cuda.Event(True), torch.cuda.Event(True)
    begin.record(); output = fn(); end.record(); end.synchronize()
    del output
    return float(begin.elapsed_time(end))


def paired(a, b, pairs):
    for _ in range(5):
        a(); b()
    torch.cuda.synchronize()
    aa, bb, savings = [], [], []
    for index in range(pairs):
        order = (("a", a), ("b", b)) if index % 2 == 0 else (("b", b), ("a", a))
        local = {name: elapsed(fn) for name, fn in order}
        aa.append(local["a"]); bb.append(local["b"]); savings.append(local["a"] - local["b"])
    return {
        "base_median_ms": statistics.median(aa),
        "candidate_median_ms": statistics.median(bb),
        "paired_saving_median_ms": statistics.median(savings),
        "wins": sum(value > 0 for value in savings),
        "pairs": pairs,
    }


def matrix(rotation=None):
    declared = 1029 if rotation is None else _combine(1029, rotation)
    return generate_input(640, 512, 2, benchmark_input_seed(declared), "dense")


@torch.no_grad()
def capture_leaves(data):
    captured = []

    def wrapper(leaves):
        captured.append(leaves.detach().clone())
        return ORIGINAL(leaves)

    with patched(False):
        sub._e107_eigh160 = wrapper
        try:
            output = sub.custom_kernel(data)
            del output
            torch.cuda.synchronize()
        finally:
            sub._e107_eigh160 = ORIGINAL
    if len(captured) != 1:
        raise RuntimeError(f"expected one n160 leaf pool, got {len(captured)}")
    return captured[0]


@torch.no_grad()
def main():
    if digest() != EXPECTED:
        raise RuntimeError(digest())
    kernel()
    actual = matrix()
    leaves = capture_leaves(actual)
    stage_production = ORIGINAL(leaves)
    stage_candidate = candidate(leaves)
    stage_delta = {
        "q_max_abs": float((stage_production[0] - stage_candidate[0]).abs().amax()),
        "l_max_abs": float((stage_production[1] - stage_candidate[1]).abs().amax()),
    }
    stage_timing = paired(lambda: ORIGINAL(leaves), lambda: candidate(leaves), 32)
    checks = []
    for rotation in (None, 17, 5907, 99173, 20260703, 1, 2, 3):
        data = actual if rotation is None else matrix(rotation)
        output = parent(data, True)
        row = {"rotation": rotation, "checker": list(check_implementation(data, output))}
        checks.append(row)
        print(row, flush=True)
    safe = all(row["checker"][0] for row in checks)
    parent_timing = paired(
        lambda: parent(actual, False), lambda: parent(actual, True), 40
    ) if safe else None
    result = {
        "experiment": "E1528 n160 FP16 shared working triangle",
        "submission_sha256": EXPECTED,
        "shared_bytes": {"production": sub._E1008_REDUCE160_BLOCK2_SHARED, "candidate": SHARED},
        "stage_delta": stage_delta,
        "stage_timing": stage_timing,
        "checks": checks,
        "parent_timing": parent_timing,
        "decision": "PROMOTION_CANDIDATE" if (
            safe and parent_timing["paired_saving_median_ms"] >= 0.10
            and parent_timing["wins"] >= 28
        ) else "NO_GO",
        "submission_sha256_at_finish": digest(),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
