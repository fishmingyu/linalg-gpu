"""Research-only scan of a shortened sixth n32 Jacobi sweep."""

from __future__ import annotations

import statistics

import torch

import submission as sub
from reference import check_implementation, generate_input


ROUNDS=(16,20,24,26,28,30)


def build():
    sources=[];names=[]
    for rounds in ROUNDS:
        name=f"tmp_n32_partial_{rounds}"
        text=(sub._N32_WARP_PAIR_SOURCE
              .replace("n32_warp_pair_jacobi",name)
              .replace("round_id < 31",f"round_id < (sweep == 5 ? {rounds} : 31)"))
        sources.append(text);names.append(name)
    image=sub._fast_nvrtc_compile("\n".join(sources),names[0])
    return {r:sub.CUDAKernel(image,n) for r,n in zip(ROUNDS,names)}


def solve(k,x):
    q=torch.empty_like(x);l=torch.empty(x.shape[:-1],device=x.device)
    k.launch((x.shape[0],1,1),(512,1,1),(x,q,l,x.shape[0]))
    return q,l


def timing(fn,warmup=10,repeat=60):
    for _ in range(warmup):fn()
    torch.cuda.synchronize();a=torch.cuda.Event(True);b=torch.cuda.Event(True);out=[]
    for _ in range(repeat):
        a.record();fn();b.record();torch.cuda.synchronize();out.append(a.elapsed_time(b))
    return out


def main():
    from research.benchmark_inputs import benchmark_input_seed
    ks=build();x=generate_input(20,32,1,benchmark_input_seed(43214),"dense")
    base=timing(lambda:sub._small_jacobi_eigh(x));print("base",statistics.median(base),min(base))
    for r,k in ks.items():
        out=solve(k,x);print(r,check_implementation(x,out))
        ts=timing(lambda:solve(k,x));print(r,statistics.median(ts),min(ts),ts)


if __name__=="__main__":main()
