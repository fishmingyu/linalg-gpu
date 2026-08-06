"""Test E525's balanced spectral leaf on mixed512 native-band rows."""

from __future__ import annotations

import statistics

import torch

import reference as ref
import submission as sub
from reference import check_implementation,generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.tmp_mixed1024_owned import mixed_labels
from utils import clear_l2_cache


@torch.no_grad()
def recursive(data):
    vectors,_=sub._e503_large_dense_recursive512_leaf(data)
    previous=torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    values=(vectors*(data@vectors)).sum(dim=1)
    values,order=values.sort(dim=-1)
    vectors=vectors.gather(2,order[:,None,:].expand(-1,512,-1))
    torch.set_float32_matmul_precision(previous)
    return vectors,values


def timed(function,repeats=12):
    function();torch.cuda.synchronize();samples=[];output=None
    for _ in range(repeats):
        clear_l2_cache();a=torch.cuda.Event(True);b=torch.cuda.Event(True)
        a.record();output=function();b.record();b.synchronize();samples.append(a.elapsed_time(b))
    return statistics.median(samples),samples,output


@torch.no_grad()
def main():
    seed=benchmark_input_seed(770001)
    full=generate_input(640,512,2,seed,"mixed")
    labels=mixed_labels(640,512,seed)
    data=full[labels==ref._MIXED_PROFILES.index("band")].contiguous()
    empty=data[:0]
    def production():return sub._mixed512_owned_exact_packed(empty,data,0)[1]
    for name,function in (("production_band",production),("recursive",lambda:recursive(data))):
        try:
            median,samples,output=timed(function)
            print(f"{name} count={data.shape[0]} median={median:.6f} samples={samples} check={check_implementation(data,output)}",flush=True)
        except Exception as error:
            torch.cuda.synchronize();print(f"{name} ERROR {type(error).__name__}: {error}",flush=True)


if __name__=="__main__":main()
