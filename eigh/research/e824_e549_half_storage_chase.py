"""E824: true FP16 working storage for the mixed1024 B32 chase.

The input common-band tensor is packed to FP16.  Reflector construction,
norms, projections, and all arithmetic stay FP32; only the in-place B32 work
matrix is half precision.  The kernel writes the final diagonal/subdiagonal
to an otherwise-uninitialized FP32 tensor consumed by the unchanged split4
tridiagonal solver.  Input conversion and output allocation are included in
all timings.  submission.py is patched only in process.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
from pathlib import Path
import statistics

import torch

import submission as sub
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research import b200_band32_safe_quad as quad
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
EXPECTED_HASH = "504cd8ce463dc221440f521fd96da83f05715e42c236615fe0e5512248796841"
OUTPUT = ROOT / "results/e824_e549_half_storage_chase.json"
NAME = "e824_e549_band32_n1024_half_storage"
ORIGINAL_CHASE = sub._e549_band32_to_tridiagonal_n1024


def source_hash():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def half_source() -> str:
    source = quad.safe_source(NAME, quad=True)
    source = source.replace(
        "#include <cuda_runtime.h>",
        "#include <cuda_runtime.h>\n#include <cuda_fp16.h>", 1,
    )
    marker = "static __device__ __forceinline__ float warp_sum(float value) {"
    proxy = """struct HalfRef {
    half* pointer;
    __device__ __forceinline__ operator float() const {
        return __half2float(*pointer);
    }
    __device__ __forceinline__ HalfRef& operator=(float value) {
        *pointer = __float2half_rn(value); return *this;
    }
    __device__ __forceinline__ HalfRef& operator-=(float value) {
        *pointer = __float2half_rn(__half2float(*pointer) - value); return *this;
    }
};
struct HalfArray {
    half* pointer;
    __device__ __forceinline__ HalfRef operator[](long long index) const {
        return HalfRef{pointer + index};
    }
};

"""
    if source.count(marker) != 1:
        raise RuntimeError("warp helper anchor changed")
    source = source.replace(marker, proxy + marker, 1)
    source = source.replace(
        "    float* __restrict__ matrices,\n    float* __restrict__ reflectors\n)",
        "    half* __restrict__ matrix_storage,\n"
        "    float* __restrict__ reflectors,\n"
        "    float* __restrict__ tridiagonal\n)", 1,
    )
    if "half* __restrict__ matrix_storage" not in source:
        raise RuntimeError("kernel signature anchor changed")
    local_marker = "    const int tid = threadIdx.x;"
    if source.count(local_marker) != 1:
        raise RuntimeError("kernel local anchor changed")
    source = source.replace(
        local_marker,
        local_marker + "\n    HalfArray matrices{matrix_storage};",
        1,
    )

    tail = "        cluster.sync();\n    }\n}\n"
    if not source.endswith(tail):
        raise RuntimeError("kernel tail changed")
    extract = """        cluster.sync();
    }
    cluster.sync();
    if (rank == 0) {
        for (int axis = tid; axis < n; axis += blockDim.x) {
            tridiagonal[matrix_base + (long long)axis * n + axis] =
                matrices[matrix_base + (long long)axis * n + axis];
            if (axis + 1 < n)
                tridiagonal[matrix_base + (long long)(axis + 1) * n + axis] =
                    matrices[matrix_base + (long long)(axis + 1) * n + axis];
        }
    }
}
"""
    return source[: -len(tail)] + extract


_KERNEL = None


def kernel():
    global _KERNEL
    if _KERNEL is None:
        _KERNEL = sub.CUDAKernel(sub._fast_nvrtc_compile(half_source(), NAME), NAME)
    return _KERNEL


@torch.no_grad()
def half_chase(matrix: torch.Tensor):
    working = matrix.to(torch.float16)
    tridiagonal = torch.empty_like(matrix)
    reflectors = torch.empty(
        (matrix.shape[0], 1024, 32, 64), device=matrix.device, dtype=torch.float32
    )
    kernel().launch(
        (matrix.shape[0] * 4, 1, 1), (1024, 1, 1),
        (working, reflectors, tridiagonal),
    )
    return tridiagonal, reflectors


@contextlib.contextmanager
def patched(candidate: bool):
    sub._e549_band32_to_tridiagonal_n1024 = half_chase if candidate else ORIGINAL_CHASE
    try:
        yield
    finally:
        sub._e549_band32_to_tridiagonal_n1024 = ORIGINAL_CHASE


def matrix_for(rotation=None):
    declared = 770002 if rotation is None else _combine(770002, rotation)
    return generate_input(60, 1024, 2, benchmark_input_seed(declared), "mixed")


@torch.no_grad()
def parent(matrix, candidate):
    with patched(candidate): return sub.custom_kernel(matrix)


@torch.no_grad()
def common_band(matrix):
    exact = matrix[quad.exact_mask(matrix)].contiguous()
    return quad.common_band(exact)[0]


def elapsed(function):
    clear_l2_cache(); begin=torch.cuda.Event(True); end=torch.cuda.Event(True)
    begin.record(); output=function(); end.record(); end.synchronize()
    value=float(begin.elapsed_time(end)); del output; return value


def paired(old,new,pairs):
    old();new();new();old(); a=[];b=[];s=[]
    for i in range(pairs):
        order=((False,old),(True,new)) if not i&1 else ((True,new),(False,old)); row={}
        for label,fn in order: row[label]=elapsed(fn)
        a.append(row[False]);b.append(row[True]);s.append(row[False]-row[True])
    return {"old_median_ms":statistics.median(a),"new_median_ms":statistics.median(b),
            "paired_saving_median_ms":statistics.median(s),"new_wins":sum(x>0 for x in s),
            "old_samples_ms":a,"new_samples_ms":b,"paired_savings_ms":s}


@torch.no_grad()
def main():
    if source_hash()!=EXPECTED_HASH: raise RuntimeError(source_hash())
    if int(torch.cuda.current_stream().cuda_stream)!=int(torch.cuda.default_stream().cuda_stream): raise RuntimeError("default stream required")
    matrix=matrix_for(); band=common_band(matrix)
    production=ORIGINAL_CHASE(band); candidate=half_chase(band)
    numerical={
        "tridiagonal_max_abs":float((production[0]-candidate[0]).abs().amax().item()),
        "reflector_max_abs":float((production[1]-candidate[1]).abs().amax().item()),
        "candidate_finite":bool(torch.isfinite(candidate[0].diagonal(dim1=-2,dim2=-1)).all().item() and torch.isfinite(candidate[1]).all().item()),
    }
    stage=paired(lambda:ORIGINAL_CHASE(band),lambda:half_chase(band),20)
    checker=list(check_implementation(matrix,parent(matrix,True)))
    parent_timing=paired(lambda:parent(matrix,False),lambda:parent(matrix,True),24) if checker[0] and stage["paired_saving_median_ms"]>0.5 else None
    rotations=[]
    if parent_timing is not None and parent_timing["paired_saving_median_ms"]>0.5:
        for rotation in (17,5907,99173,20260703,271828,314159):
            local=matrix_for(rotation); local_checker=list(check_implementation(local,parent(local,True)))
            rotations.append({"rotation":rotation,"checker":local_checker}); print(rotation,local_checker,flush=True)
            if not local_checker[0]: break
    result={"experiment":"E824 E549 half-storage chase","submission_sha256":EXPECTED_HASH,
            "band_shape":list(band.shape),"numerical":numerical,"stage":stage,"checker":checker,
            "parent":parent_timing,"rotations":rotations,
            "submission_sha256_at_finish":source_hash(),"submission_modified":False}
    OUTPUT.write_text(json.dumps(result,indent=2)+"\n"); print(json.dumps(result,indent=2),flush=True)


if __name__=="__main__": main()
