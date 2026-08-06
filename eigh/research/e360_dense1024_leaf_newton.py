"""Paired dense1024 parent timing for the matrix-form n256 leaf Newton."""
from __future__ import annotations
import statistics,torch
import submission as sub
from reference import check_implementation,generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.e358_mixed_shared_newton_forms import leaf_matrix
@torch.no_grad()
def call(x,candidate):
 orig=sub._e208_dense1024_leaf_eigh
 if candidate:sub._e208_dense1024_leaf_eigh=leaf_matrix
 try:return sub.custom_kernel(x)
 finally:sub._e208_dense1024_leaf_eigh=orig
@torch.no_grad()
def main():
 x=generate_input(60,1024,2,benchmark_input_seed(75342),"dense");call(x,0);call(x,1);torch.cuda.synchronize();samples={"base":[],"candidate":[]}
 for repeat in range(16):
  order=("base","candidate") if repeat%2==0 else ("candidate","base")
  for name in order:
   a=torch.cuda.Event(True);b=torch.cuda.Event(True);a.record();o=call(x,name=="candidate");b.record();b.synchronize();samples[name].append(a.elapsed_time(b))
 med={k:statistics.median(v) for k,v in samples.items()};out=call(x,1);print(f"samples={samples}");print(f"medians={med} speedup={med['base']/med['candidate']:.5f} check={check_implementation(x,out)}")
if __name__=="__main__":main()
