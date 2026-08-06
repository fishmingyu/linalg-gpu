"""Complete-parent validation of the n320 reduction at 768 threads."""
from __future__ import annotations
from contextlib import contextmanager
import statistics,torch
import submission as sub
from research.e325_n320_block4 import leaf
from reference import check_implementation,generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache
@contextmanager
def patched():
 old=sub.owned_eigh_n320;sub.owned_eigh_n320=leaf
 try:yield
 finally:sub.owned_eigh_n320=old
def timed(fn,repeats=6):
 fn();torch.cuda.synchronize();s=[]
 for _ in range(repeats):
  clear_l2_cache();a=torch.cuda.Event(True);b=torch.cuda.Event(True);a.record();o=fn();b.record();b.synchronize();s.append(a.elapsed_time(b));del o
 return statistics.median(s),s
@torch.no_grad()
def main():
 for seed in (770001,17,5907,99173,20260703):
  x=generate_input(640,512,2,benchmark_input_seed(seed),"mixed")
  if seed==770001:
   base_med,base_s=timed(lambda:sub.custom_kernel(x),5)
   print(f"seed={seed} baseline={base_med:.4f} samples={base_s}")
  with patched():med,s=timed(lambda:sub.custom_kernel(x),5 if seed==770001 else 2);out=sub.custom_kernel(x);good,msg=check_implementation(x,out)
  print(f"seed={seed} median={med:.4f} samples={s} check={good} {msg}")
if __name__=="__main__":main()
