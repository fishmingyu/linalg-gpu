"""E568: two/three-step TRSM iterative-refinement screen."""

from __future__ import annotations

import statistics
import torch
import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.e566_nearrank_trsm256_refine import call
from utils import clear_l2_cache

SEEDS = [770005 + x for x in (0, 1, 7, 17, 41, 97, 211, 509, 1009, 4093, 8191, 16381)]

@torch.no_grad()
def main():
    for steps in (2, 3):
        passed = 0
        for declared in SEEDS:
            data=generate_input(60,1024,0,benchmark_input_seed(declared),"nearrank")
            output=call(data,"second","highest",guarded=False,refinement_steps=steps)
            torch.cuda.synchronize(); checked=check_implementation(data,output); passed+=checked[0]
            print(steps,declared,checked,flush=True)
        data=generate_input(60,1024,0,benchmark_input_seed(770005),"nearrank")
        funcs={"production":lambda:sub.custom_kernel(data),"candidate":lambda s=steps:call(data,"second","highest",refinement_steps=s)}
        for f in funcs.values():f()
        torch.cuda.synchronize(); samples={k:[] for k in funcs}; deltas=[]
        for pair in range(12):
            order=("production","candidate") if pair%2==0 else ("candidate","production");local={}
            for name in order:
                clear_l2_cache();a=torch.cuda.Event(True);b=torch.cuda.Event(True);a.record();funcs[name]();b.record();b.synchronize();local[name]=a.elapsed_time(b);samples[name].append(local[name])
            deltas.append(local["candidate"]-local["production"])
        print("SUMMARY",steps,passed,len(SEEDS),statistics.median(samples["production"]),statistics.median(samples["candidate"]),statistics.median(deltas),samples,flush=True)

if __name__=="__main__":main()
