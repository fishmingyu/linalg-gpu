"""Use the E243 sparse compact-WY replay in dense2048 n512 leaves."""
from __future__ import annotations
from contextlib import contextmanager
import statistics,torch
import submission as sub
from reference import check_implementation,generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache

@contextmanager
def patched():
 old=sub._e095_band32_backtransform
 sub._e095_band32_backtransform=lambda q,r,**_:sub._e243_band32_sparse_wy_replay(q,r)
 try:yield
 finally:sub._e095_band32_backtransform=old
def timed(fn,repeats=7):
 fn();torch.cuda.synchronize();s=[]
 for _ in range(repeats):
  clear_l2_cache();a=torch.cuda.Event(True);b=torch.cuda.Event(True);a.record();o=fn();b.record();b.synchronize();s.append(a.elapsed_time(b));del o
 return statistics.median(s),s
@torch.no_grad()
def main():
 for declared in (224466,224467,17,5907,99173):
  x=generate_input(8,2048,1,benchmark_input_seed(declared),"dense")
  with patched():
   med,s=timed(lambda:sub.custom_kernel(x),repeats=5 if declared==224466 else 2)
   out=sub.custom_kernel(x);good,msg=check_implementation(x,out)
  print(f"seed={declared} median={med:.4f} samples={s} check={good} {msg}")
if __name__=="__main__":main()
