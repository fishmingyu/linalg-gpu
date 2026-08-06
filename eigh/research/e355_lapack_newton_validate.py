"""Paired/rotation validation of both LAPACK matrix-form Newton steps."""
from __future__ import annotations
import statistics,torch
import submission as sub
from reference import check_implementation,generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.e354_lapack_newton_matrix_forms import inner,outer
@torch.no_grad()
def call(x,candidate):
 oi=sub.lapack_even_manual;oo=sub._lapack_even_guarded_fast
 if candidate:sub.lapack_even_manual=inner;sub._lapack_even_guarded_fast=outer
 try:return sub.custom_kernel(x)
 finally:sub.lapack_even_manual=oi;sub._lapack_even_guarded_fast=oo
@torch.no_grad()
def main():
 x=generate_input(640,512,0,benchmark_input_seed(780001),"lapack_dense_even_spectrum");call(x,0);call(x,1);torch.cuda.synchronize();samples={"base":[],"candidate":[]}
 for repeat in range(16):
  order=("base","candidate") if repeat%2==0 else ("candidate","base")
  for name in order:
   a=torch.cuda.Event(True);b=torch.cuda.Event(True);a.record();o=call(x,name=="candidate");b.record();b.synchronize();samples[name].append(a.elapsed_time(b))
 med={k:statistics.median(v) for k,v in samples.items()};print(f"samples={samples}");print(f"medians={med} speedup={med['base']/med['candidate']:.5f}")
 for seed in (17,5907,99173,20260703,314159,675891,1234567,42424242):
  y=generate_input(640,512,0,benchmark_input_seed(seed),"lapack_dense_even_spectrum");out=call(y,1);print(seed,check_implementation(y,out),flush=True)
if __name__=="__main__":main()
