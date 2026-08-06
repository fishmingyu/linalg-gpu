"""E571: shrink dense512 split320 boundary Rayleigh--Ritz window."""

from __future__ import annotations
import inspect, statistics
import torch
import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache

ORIGINAL=sub._e083_split320
SOURCE=inspect.getsource(ORIGINAL)
OLD="    begin, end = rank - 16, rank + 16\n"
assert SOURCE.count(OLD)==1

def make(width):
    name=f"e571_split320_b{2*width}"
    src=SOURCE.replace("def _e083_split320(",f"def {name}(",1).replace(OLD,f"    begin, end = rank - {width}, rank + {width}\n",1)
    exec(src,sub.__dict__)
    return sub.__dict__[name]

CANDIDATES={f"b{2*w}":make(w) for w in (4,8,12)}

@torch.no_grad()
def call(data,fn=None):
    if fn is None:return sub.custom_kernel(data)
    old=sub._e083_split320;sub._e083_split320=fn
    try:return sub.custom_kernel(data)
    finally:sub._e083_split320=old

@torch.no_grad()
def main():
    data=generate_input(640,512,2,benchmark_input_seed(1029),"dense")
    funcs={"production":lambda:call(data)};funcs.update({k:lambda f=f:call(data,f) for k,f in CANDIDATES.items()})
    for f in funcs.values():f()
    torch.cuda.synchronize();samples={k:[] for k in funcs};outputs={};order=tuple(funcs)
    for repeat in range(16):
        seq=order if repeat%2==0 else tuple(reversed(order))
        for name in seq:
            clear_l2_cache();a=torch.cuda.Event(True);b=torch.cuda.Event(True);a.record();outputs[name]=funcs[name]();b.record();b.synchronize();samples[name].append(a.elapsed_time(b))
    for name in funcs:print(name,statistics.median(samples[name]),samples[name],check_implementation(data,outputs[name]),flush=True)

if __name__=="__main__":main()
