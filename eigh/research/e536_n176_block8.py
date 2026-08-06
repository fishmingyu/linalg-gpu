"""B=8 Householder-panel reduction for the public n176 path."""

from __future__ import annotations

from functools import lru_cache
import statistics

import torch

import submission as sub
from reference import check_implementation,generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


@lru_cache(maxsize=None)
def kernel(block):
    name=f"e536_reduce176_block{block}"
    source=(sub._E185_N176_BLOCK4_REDUCE_SOURCE
        .replace("constexpr int N=176,TRI=N*(N+1)/2,B=4;",f"constexpr int N=176,TRI=N*(N+1)/2,B={block};")
        .replace(sub._E185_N176_BLOCK4_REDUCE_NAME,name))
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source,name),name)


@torch.no_grad()
def reduce(data,block):
    batch=data.shape[0];saved=torch.empty_like(data)
    diagonal=torch.empty(data.shape[:-1],device=data.device);off=torch.empty_like(diagonal)
    timers=torch.empty((batch,5),device=data.device,dtype=torch.int64)
    shared=(176*177//2+2*block*176+176+32+2*block)*4
    kernel(block).launch((batch,1,1),(768,1,1),(data,saved,diagonal,off,timers),shared_mem=shared)
    return saved,diagonal,off,timers


@torch.no_grad()
def solve(data,block):
    batch=data.shape[0];saved,diagonal,off,timers=reduce(data,block)
    vectors=torch.empty_like(data);values=torch.empty_like(diagonal)
    sub._e148_solve176_kernel(23,parallel_mgs=True).launch(
        (batch*2,1,1),(256,1,1),(saved,diagonal,off,vectors,values,timers),
        shared_mem=sub._E148_SOLVE176_SHARED_BYTES,
    )
    vectors=sub._tensor_wy_backtransform_saved_(vectors,saved)
    return vectors,values


def timed(function,repeats=20):
    function();torch.cuda.synchronize();samples=[];output=None
    for _ in range(repeats):
        clear_l2_cache();a=torch.cuda.Event(True);b=torch.cuda.Event(True)
        a.record();output=function();b.record();b.synchronize();samples.append(a.elapsed_time(b))
    return statistics.median(samples),samples,output


@torch.no_grad()
def main():
    data=generate_input(40,176,1,benchmark_input_seed(423011),"dense")
    for block in (4,8,16):
        reduce_fn=(lambda:sub._e185_fast_n176_eigh(data)) if block==4 else (lambda b=block:solve(data,b))
        try:
            median,samples,output=timed(reduce_fn)
            print(f"block={block} median={median:.6f} samples={samples} check={check_implementation(data,output)}",flush=True)
        except Exception as error:
            torch.cuda.synchronize();print(f"block={block} ERROR {type(error).__name__}: {error}",flush=True)


if __name__=="__main__":main()
