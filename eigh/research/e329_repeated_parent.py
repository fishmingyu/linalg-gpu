"""Complete mixed512 parent A/B for width48 + Sylvester + Newton."""
from __future__ import annotations
from contextlib import contextmanager
import statistics,torch
import submission as sub
from reference import check_implementation,generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.e328_repeated_sylvester import candidate
from utils import clear_l2_cache
@contextmanager
def patched():
 old=sub.mixed_repeated_krylov_eigh
 sub.mixed_repeated_krylov_eigh=lambda data,seed_width=80:candidate(data,48,old)
 try:yield
 finally:sub.mixed_repeated_krylov_eigh=old
def timed(fn,repeats=6):
 fn();torch.cuda.synchronize();s=[]
 for _ in range(repeats):
  clear_l2_cache();a=torch.cuda.Event(True);b=torch.cuda.Event(True);a.record();o=fn();b.record();b.synchronize();s.append(a.elapsed_time(b));del o
 return statistics.median(s),s
@torch.no_grad()
def main():
 for seed in (770001,17,5907,99173,20260703,314159,675891):
  data=generate_input(640,512,2,benchmark_input_seed(seed),"mixed")
  if seed==770001:
   bm,bs=timed(lambda:sub.custom_kernel(data),6);print(f"baseline={bm:.4f} samples={bs}")
  with patched():med,s=timed(lambda:sub.custom_kernel(data),6 if seed==770001 else 2);out=sub.custom_kernel(data);good,msg=check_implementation(data,out)
  print(f"seed={seed} median={med:.4f} samples={s} check={good} {msg}")
if __name__=="__main__":main()
