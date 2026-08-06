"""E1614: skip n1024 structural-band loads for non-exact top-level routes."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import statistics

import torch
import triton
import triton.language as tl

import submission as sub
from reference import generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


ROOT=Path(__file__).resolve().parents[1]
EXPECTED="71ea1cef48cdd8dc56a6169fc39588eba92a5c23be6e74ce2b5f607b250e2e60"
OUTPUT=ROOT/"results/e1614_exact_filtered_band_scan.json"


@triton.jit
def filtered_flags_kernel(matrix,route,outside_nonzero,ring_nonzero,chunks_per_matrix:tl.constexpr,N:tl.constexpr,BLOCK:tl.constexpr):
    program=tl.program_id(0); batch=program//chunks_per_matrix; chunk=program-batch*chunks_per_matrix
    exact=tl.load(route+batch)==3
    element=chunk*BLOCK+tl.arange(0,BLOCK); valid=(element<N*N)&exact
    row=element//N; column=element-row*N; distance=tl.abs(row-column)
    value=tl.load(matrix+batch*N*N+element,mask=valid,other=0.0); nonzero=value!=0.0
    outside=tl.max(tl.where(valid&(distance>32)&nonzero,1,0),axis=0)
    ring=tl.max(tl.where(valid&(distance==32)&nonzero,1,0),axis=0)
    tl.atomic_or(outside_nonzero+batch,outside); tl.atomic_or(ring_nonzero+batch,ring)


@torch.no_grad()
def filtered(matrix,route):
    batch=matrix.shape[0]; outside=torch.zeros(batch,device=matrix.device,dtype=torch.int32); ring=torch.zeros_like(outside)
    block=4096; chunks=triton.cdiv(1024*1024,block)
    filtered_flags_kernel[(batch*chunks,)](matrix,route,outside,ring,chunks_per_matrix=chunks,N=1024,BLOCK=block,num_warps=8,num_stages=1)
    return (outside==0)&(ring!=0)


def elapsed(fn):
    clear_l2_cache(); begin,end=torch.cuda.Event(True),torch.cuda.Event(True)
    begin.record(); output=fn(); end.record(); end.synchronize(); value=float(begin.elapsed_time(end)); del output
    return value


def main():
    digest=hashlib.sha256((ROOT/"submission.py").read_bytes()).hexdigest()
    if digest!=EXPECTED: raise RuntimeError(digest)
    data=generate_input(60,1024,2,benchmark_input_seed(770002),"mixed")
    _,repeated,_,stats=sub._e094_fused_n1024_route(data)
    route=torch.empty(60,device=data.device,dtype=torch.int32); counts=torch.empty(4,device=data.device,dtype=torch.int32)
    sub._e1240_mixed1024_route_ids_kernel[(1,)](stats,repeated,route,counts,batch=60,STATS_STRIDE=stats.stride(0),BLOCK=64,num_warps=4,num_stages=1)
    base=sub._e549_native_band32_mask(data); trial=filtered(data,route); torch.cuda.synchronize()
    exact=route==3; equality=bool(torch.equal(base&exact,trial&exact))
    functions={"production":lambda:sub._e549_native_band32_mask(data),"filtered":lambda:filtered(data,route)}
    for fn in functions.values(): fn()
    torch.cuda.synchronize(); samples={name:[] for name in functions}; savings=[]
    for index in range(80):
        order=tuple(functions) if index%2==0 else tuple(reversed(functions)); row={}
        for name in order: row[name]=elapsed(functions[name]);samples[name].append(row[name])
        savings.append(row["production"]-row["filtered"])
    result={"experiment":"E1614 exact-filtered native-band scan","submission_sha256":digest,"exact_equality":equality,
            "exact_count":int(exact.sum()),"native_exact_count":int((base&exact).sum()),
            "medians_ms":{name:statistics.median(row) for name,row in samples.items()},
            "paired_saving_median_ms":statistics.median(savings),"wins":sum(value>0 for value in savings),"pairs":len(savings),
            "submission_modified":False}
    OUTPUT.write_text(json.dumps(result,indent=2)+"\n");print(json.dumps(result,indent=2))


if __name__=="__main__": main()
