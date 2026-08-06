"""Paired and rotation validation for the matrix-form dense512 Newton."""
from __future__ import annotations
import statistics,torch
import submission as sub
from reference import check_implementation,generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.e352_dense_newton_forms import matrix_form
@torch.no_grad()
def call(x,impl):
 orig=sub._e083_dense512;sub._e083_dense512=impl
 try:return sub.custom_kernel(x)
 finally:sub._e083_dense512=orig
@torch.no_grad()
def main():
 base=sub._e083_dense512;x=generate_input(640,512,2,benchmark_input_seed(1029),"dense");call(x,base);call(x,matrix_form);torch.cuda.synchronize();samples={"base":[],"candidate":[]}
 for repeat in range(16):
  order=("base","candidate") if repeat%2==0 else ("candidate","base")
  for name in order:
   a=torch.cuda.Event(True);b=torch.cuda.Event(True);a.record();o=call(x,base if name=="base" else matrix_form);b.record();b.synchronize();samples[name].append(a.elapsed_time(b))
 med={k:statistics.median(v) for k,v in samples.items()};print(f"samples={samples}");print(f"medians={med} speedup={med['base']/med['candidate']:.5f}")
 for seed in (17,5907,99173,20260703,314159,675891,1234567,42424242):
  y=generate_input(640,512,2,benchmark_input_seed(seed),"dense");out=call(y,matrix_form);print(seed,check_implementation(y,out),flush=True)
if __name__=="__main__":main()
