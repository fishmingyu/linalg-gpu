"""Paired/rotation validation for all rankdef matrix-form Newtons."""
from __future__ import annotations
import statistics,torch
import submission as sub
from reference import check_implementation,generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.e356_rankdef_newton_matrix_forms import positive_matrix,outer_matrix
@torch.no_grad()
def call(x,candidate):
 op=sub._rankdef_positive384_fast;oo=sub._rankdef_eigh_512_guarded
 if candidate:sub._rankdef_positive384_fast=positive_matrix;sub._rankdef_eigh_512_guarded=outer_matrix
 try:return sub.custom_kernel(x)
 finally:sub._rankdef_positive384_fast=op;sub._rankdef_eigh_512_guarded=oo
@torch.no_grad()
def main():
 x=generate_input(640,512,0,benchmark_input_seed(770003),"rankdef");call(x,0);call(x,1);torch.cuda.synchronize();samples={"base":[],"candidate":[]}
 for repeat in range(16):
  order=("base","candidate") if repeat%2==0 else ("candidate","base")
  for name in order:
   a=torch.cuda.Event(True);b=torch.cuda.Event(True);a.record();o=call(x,name=="candidate");b.record();b.synchronize();samples[name].append(a.elapsed_time(b))
 med={k:statistics.median(v) for k,v in samples.items()};print(f"samples={samples}");print(f"medians={med} speedup={med['base']/med['candidate']:.5f}")
 for seed in (17,5907,99173,20260703,314159,675891,1234567,9876543,42424242,8675309):
  y=generate_input(640,512,0,benchmark_input_seed(seed),"rankdef");out=call(y,1);print(seed,check_implementation(y,out),flush=True)
if __name__=="__main__":main()
