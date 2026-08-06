"""Measure which mixed512 profiles are accepted by the rank320 dense route."""

from __future__ import annotations

import statistics

import torch

import reference as ref
import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.tmp_mixed1024_owned import mixed_labels
from utils import clear_l2_cache


def timed(function,repeats=7):
    function();torch.cuda.synchronize();samples=[];output=None
    for _ in range(repeats):
        clear_l2_cache();a=torch.cuda.Event(True);b=torch.cuda.Event(True)
        a.record();output=function();b.record();b.synchronize();samples.append(a.elapsed_time(b))
    return statistics.median(samples),samples,output


@torch.no_grad()
def main():
    seed=benchmark_input_seed(770001)
    data=generate_input(640,512,2,seed,"mixed")
    labels=mixed_labels(640,512,seed)
    passing=[]
    for index,name in enumerate(ref._MIXED_PROFILES):
        local=data[labels==index].contiguous()
        try:
            output=sub.mixed_dense_fast(local)
            check=check_implementation(local,output)
            print(f"profile={name} count={local.shape[0]} check={check}",flush=True)
            if check[0]:passing.append(index)
        except Exception as error:
            torch.cuda.synchronize();print(f"profile={name} ERROR {type(error).__name__}: {error}",flush=True)
    for names in (("dense",),("dense","rowscale"),("dense","psd"),("dense","psd","rowscale")):
        mask=torch.zeros_like(labels,dtype=torch.bool)
        for name in names:mask|=labels==ref._MIXED_PROFILES.index(name)
        local=data[mask].contiguous()
        median,samples,output=timed(lambda x=local:sub.mixed_dense_fast(x))
        print(f"combined={names} count={local.shape[0]} median={median:.6f} samples={samples} check={check_implementation(local,output)}",flush=True)


if __name__=="__main__":main()
