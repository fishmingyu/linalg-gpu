"""Oversampling-width sweep for the mixed512 repeated-spectrum solver."""
from __future__ import annotations
from contextlib import contextmanager
import statistics,torch
import submission as sub
from reference import check_implementation,generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache
def timed(fn,repeats=7):
 fn();torch.cuda.synchronize();s=[]
 for _ in range(repeats):
  clear_l2_cache();a=torch.cuda.Event(True);b=torch.cuda.Event(True);a.record();o=fn();b.record();b.synchronize();s.append(a.elapsed_time(b));del o
 return statistics.median(s),s
@contextmanager
def patched(width):
 old=sub.mixed_repeated_krylov_eigh
 sub.mixed_repeated_krylov_eigh=lambda data,seed_width=80:old(data,seed_width=width)
 try:yield
 finally:sub.mixed_repeated_krylov_eigh=old
@torch.no_grad()
def main():
 data=generate_input(640,512,2,benchmark_input_seed(770001),"mixed");rep=data[sub.mixed_profile_masks(data)["repeated"]].contiguous()
 for w in (80,64,48,40,32):
  fn=lambda w=w:sub.mixed_repeated_krylov_eigh(rep,seed_width=w);med,s=timed(fn);out=fn();print(f"width={w} direct_ms={med:.4f} samples={s} check={check_implementation(rep,out)}")
 for w in (64,48,40,32):
  with patched(w):med,s=timed(lambda:sub.custom_kernel(data),repeats=5);out=sub.custom_kernel(data);good,msg=check_implementation(data,out)
  print(f"parent width={w} median={med:.4f} samples={s} check={good} {msg}")
if __name__=="__main__":main()
