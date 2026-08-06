"""Paired alternating parent timing for E329 under GB200 clock drift."""
from __future__ import annotations
import statistics,torch
import submission as sub
from reference import generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.e328_repeated_sylvester import candidate
from utils import clear_l2_cache
def run(data,fn):
 clear_l2_cache();a=torch.cuda.Event(True);b=torch.cuda.Event(True);a.record();o=fn(data);b.record();b.synchronize();del o;return a.elapsed_time(b)
@torch.no_grad()
def main():
 data=generate_input(640,512,2,benchmark_input_seed(770001),"mixed");old=sub.mixed_repeated_krylov_eigh
 def base(x):return sub.custom_kernel(x)
 def cand(x):
  sub.mixed_repeated_krylov_eigh=lambda d,seed_width=80:candidate(d,48,old)
  try:return sub.custom_kernel(x)
  finally:sub.mixed_repeated_krylov_eigh=old
 for _ in range(4):base(data);cand(data)
 torch.cuda.synchronize();bs=[];cs=[]
 for i in range(12):
  if i%2==0:b=run(data,base);c=run(data,cand)
  else:c=run(data,cand);b=run(data,base)
  bs.append(b);cs.append(c);print(f"pair={i} baseline={b:.4f} candidate={c:.4f} delta={c-b:+.4f}")
 print(f"baseline_median={statistics.median(bs):.4f} candidate_median={statistics.median(cs):.4f} delta_median={statistics.median([c-b for b,c in zip(bs,cs)]):+.4f}")
if __name__=="__main__":main()
