"""E1288: stage row-major leaf eigenvectors in padded shared memory for MGS.

The current adjacent-column MGS sends every lane to a different 128-byte line.
This candidate performs one coalesced global load/store and runs the identical
two-color adjacent repair from a padded shared layout.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import ctypes
import functools
import hashlib
import json
from pathlib import Path

import torch

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.e1057_b32_publish_barrier import paired


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "8f6e97573c32e6802c9fb909a71d20ee456ea63b14f600c5a24b4db9fe61429f"
ORIGINAL_N128 = sub._e196_lapack_n128_leaf_eigh
ORIGINAL_N96 = sub._e204_rankdef_n96_eigh


def digest() -> str:
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def source(n: int) -> tuple[str, str, int]:
    name = f"e1288_n{n}_adjacent_mgs_shared"
    minimum_blocks = 3 if n == 128 else 5
    pitch = n + 1
    shared = n * pitch * 4
    text = f'''\
#include <cuda_runtime.h>
extern "C" __global__ __launch_bounds__(256,{minimum_blocks})
void {name}(float*__restrict__ q,const float*__restrict__ values,int batch){{
 constexpr int N={n},PITCH={pitch};
 int matrix=blockIdx.x;if(matrix>=batch)return;
 int tid=threadIdx.x,warp=tid>>5,lane=tid&31;
 float*global_q=q+(long long)matrix*N*N;
 const float*local_l=values+(long long)matrix*N;
 extern __shared__ float local_q[];
 for(int index=tid;index<N*N;index+=256){{
  int row=index/N,column=index-row*N;
  local_q[row*PITCH+column]=global_q[index];
 }}
 __syncthreads();
 #pragma unroll
 for(int parity=0;parity<2;++parity){{
  for(int column=1+parity+2*warp;column<N;column+=16){{
   float gap=local_l[column]-local_l[column-1];
   if(gap<5.0e-3f){{
    float dot=0.f;
    #pragma unroll
    for(int row=lane;row<N;row+=32)
     dot=fmaf(local_q[row*PITCH+column-1],local_q[row*PITCH+column],dot);
    #pragma unroll
    for(int offset=16;offset>0;offset>>=1)
     dot+=__shfl_down_sync(0xffffffffu,dot,offset);
    dot=__shfl_sync(0xffffffffu,dot,0);
    float inverse=rsqrtf(fmaxf(1.f-dot*dot,1.0e-12f));
    #pragma unroll
    for(int row=lane;row<N;row+=32)
     local_q[row*PITCH+column]=(local_q[row*PITCH+column]
      -dot*local_q[row*PITCH+column-1])*inverse;
   }}
  }}
  __syncthreads();
 }}
 for(int index=tid;index<N*N;index+=256){{
  int row=index/N,column=index-row*N;
  global_q[index]=local_q[row*PITCH+column];
 }}
}}
'''
    return text, name, shared


@functools.cache
def kernel(n: int):
    text, name, shared = source(n)
    return sub.CUDAKernel(sub._fast_nvrtc_compile(text, name), name), shared


def attributes(value) -> dict[str, int]:
    library = sub._fast_ctypes_driver()
    library.cuFuncGetAttribute.restype = ctypes.c_int
    library.cuFuncGetAttribute.argtypes = [
        ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_void_p
    ]
    output = {}
    for label, attribute in (
        ("max_threads", 0), ("static_shared", 1),
        ("local_bytes", 3), ("registers", 4),
    ):
        result = ctypes.c_int()
        error = library.cuFuncGetAttribute(
            ctypes.byref(result), attribute, value._func
        )
        if error:
            raise RuntimeError((label, error))
        output[label] = result.value
    return output


@torch.no_grad()
def leaf_n128(data: torch.Tensor):
    batch = data.shape[0]
    vectors = torch.empty_like(data)
    values = torch.empty(data.shape[:-1], device=data.device, dtype=torch.float32)
    saved = torch.empty_like(data)
    diagonal = torch.empty_like(values)
    off = torch.empty_like(values)
    workspace = torch.empty_like(data)
    timers = torch.zeros((batch, 5), device=data.device, dtype=torch.int64)
    sub._e196_lapack_n128_reduce_kernel().launch(
        (batch, 1, 1),
        (256, 1, 1),
        (data, saved, diagonal, off, timers),
        shared_mem=sub._E196_N128_REDUCE_SHARED_BYTES,
    )
    sub._e1282_n128_solve_kernel().launch_pdl(
        (batch, 1, 1),
        (128, 1, 1),
        (diagonal, off, vectors, values, workspace, timers),
    )
    mgs, shared = kernel(128)
    mgs.launch(
        (batch, 1, 1), (256, 1, 1), (vectors, values, batch), shared_mem=shared
    )
    return (
        sub._tensor_wy_backtransform_saved_(
            vectors, saved, factor_warps=2, block_cols=128
        ),
        values,
    )


@torch.no_grad()
def leaf_n96(data: torch.Tensor):
    batch = data.shape[0]
    vectors = torch.empty_like(data)
    values = torch.empty(data.shape[:-1], device=data.device, dtype=torch.float32)
    saved = torch.empty_like(data)
    diagonal = torch.empty_like(values)
    off = torch.empty_like(values)
    workspace = torch.empty_like(data)
    timers = torch.empty((batch, 5), device=data.device, dtype=torch.int64)
    sub._e204_rankdef_n96_reduce_kernel().launch(
        (batch, 1, 1),
        (192, 1, 1),
        (data, saved, diagonal, off, timers),
        shared_mem=sub._E204_RANKDEF_N96_REDUCE_SHARED,
    )
    sub._e1284_n96_solve_kernel().launch(
        (batch, 1, 1),
        (96, 1, 1),
        (diagonal, off, vectors, values, workspace),
    )
    mgs, shared = kernel(96)
    mgs.launch(
        (batch, 1, 1), (256, 1, 1), (vectors, values, batch), shared_mem=shared
    )
    return sub._tensor_wy_backtransform_saved_(vectors, saved), values


@contextmanager
def patched(mode: str):
    name = "_e196_lapack_n128_leaf_eigh" if mode == "n128" else "_e204_rankdef_n96_eigh"
    candidate = leaf_n128 if mode == "n128" else leaf_n96
    original = getattr(sub, name)
    setattr(sub, name, candidate)
    try:
        yield
    finally:
        setattr(sub, name, original)


@torch.no_grad()
def parent(data: torch.Tensor, mode: str, enabled: bool):
    if enabled:
        with patched(mode):
            return sub.custom_kernel(data)
    return sub.custom_kernel(data)


@torch.no_grad()
def capture(data: torch.Tensor, mode: str) -> torch.Tensor:
    name = "_e196_lapack_n128_leaf_eigh" if mode == "n128" else "_e204_rankdef_n96_eigh"
    original = getattr(sub, name)
    values = []

    def wrapper(value):
        if not values:
            values.append(value.detach().clone())
        return original(value)

    setattr(sub, name, wrapper)
    try:
        output = sub.custom_kernel(data)
        del output
        torch.cuda.synchronize()
    finally:
        setattr(sub, name, original)
    if len(values) != 1:
        raise RuntimeError(f"capture count {len(values)}")
    return values[0]


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("n96", "n128"))
    args = parser.parse_args()
    mode = args.mode
    if digest() != EXPECTED:
        raise RuntimeError(f"source drift: {digest()}")
    if mode == "n128":
        data = generate_input(
            640, 512, 0, benchmark_input_seed(780001), "lapack_dense_even_spectrum"
        )
        original, candidate, n = ORIGINAL_N128, leaf_n128, 128
    else:
        data = generate_input(
            640, 512, 0, benchmark_input_seed(770003), "rankdef"
        )
        original, candidate, n = ORIGINAL_N96, leaf_n96, 96
    leaves = capture(data, mode)
    base = original(leaves)
    trial = candidate(leaves)
    checker = list(check_implementation(leaves, trial))
    leaf_timing = paired(lambda: original(leaves), lambda: candidate(leaves), 24)
    _, name, shared = source(n)
    kernel_attributes = attributes(kernel(n)[0])
    result = {
        "experiment": f"E1288 {mode} padded-shared adjacent MGS",
        "submission_sha256": EXPECTED,
        "leaf_shape": list(leaves.shape),
        "checker": checker,
        "vectors_max_abs": float((base[0] - trial[0]).abs().amax()),
        "values_max_abs": float((base[1] - trial[1]).abs().amax()),
        "kernel": name,
        "shared_bytes": shared,
        "attributes": kernel_attributes,
        "leaf_timing": leaf_timing,
    }
    bitwise_identical = (
        result["vectors_max_abs"] == 0.0 and result["values_max_abs"] == 0.0
    )
    if bitwise_identical and leaf_timing["paired_saving_median_ms"] >= 0.15:
        trial_parent = parent(data, mode, True)
        result["parent_checker"] = list(check_implementation(data, trial_parent))
        if result["parent_checker"][0]:
            result["parent_timing"] = paired(
                lambda: parent(data, mode, False),
                lambda: parent(data, mode, True),
                32,
            )
    parent_saving = result.get("parent_timing", {}).get(
        "paired_saving_median_ms", 0.0
    )
    result["decision"] = (
        "PROMOTE_TO_ROTATIONS" if parent_saving >= 0.12 else "NO_GO_PARENT"
    )
    result["submission_sha256_at_finish"] = digest()
    result["submission_modified"] = False
    output = ROOT / f"results/e1288_{mode}_mgs_shared.json"
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
