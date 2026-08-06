"""Apply the E525 balanced n512 split directly to homogeneous dense512."""

from __future__ import annotations

import statistics

import torch

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


@torch.no_grad()
def candidate(data):
    vectors,_=sub._e503_large_dense_recursive512_leaf(data)
    previous=torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    values=(vectors*(data@vectors)).sum(dim=1)
    values,order=values.sort(dim=-1)
    vectors=vectors.gather(2,order[:,None,:].expand(-1,512,-1))
    torch.set_float32_matmul_precision(previous)
    return vectors,values


def timed(function,repeats=10):
    function();torch.cuda.synchronize();samples=[];output=None
    for _ in range(repeats):
        clear_l2_cache();a=torch.cuda.Event(True);b=torch.cuda.Event(True)
        a.record();output=function();b.record();b.synchronize();samples.append(a.elapsed_time(b))
    return statistics.median(samples),samples,output


@torch.no_grad()
def main():
    data=generate_input(640,512,2,benchmark_input_seed(1029),"dense")
    for name,function in (("production",lambda:sub.custom_kernel(data)),("recursive256",lambda:candidate(data))):
        try:
            median,samples,output=timed(function)
            print(f"{name} median={median:.6f} samples={samples} check={check_implementation(data,output)}",flush=True)
        except Exception as error:
            torch.cuda.synchronize();print(f"{name} ERROR {type(error).__name__}: {error}",flush=True)


if __name__=="__main__":main()
