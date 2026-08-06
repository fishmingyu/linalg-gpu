"""Paired parent A/B for repeated width40 and n320 block-4 reduction."""
from __future__ import annotations
import statistics,torch
import submission as sub
from reference import check_implementation,generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.e325_n320_block4 import leaf
from research.e328_repeated_sylvester import candidate
from utils import clear_l2_cache
def run(data,fn):
 clear_l2_cache();a=torch.cuda.Event(True);b=torch.cuda.Event(True);a.record();o=fn(data);b.record();b.synchronize();return a.elapsed_time(b),o
@torch.no_grad()
def main():
 data=generate_input(640,512,2,benchmark_input_seed(770001),"mixed");oldrep=sub.mixed_repeated_krylov_eigh;oldleaf=sub.owned_eigh_n320
 def base(x):return sub.custom_kernel(x)
 def cand(x):
  sub.mixed_repeated_krylov_eigh=lambda d,seed_width=80:candidate(d,40,oldrep);sub.owned_eigh_n320=leaf
  try:return sub.custom_kernel(x)
  finally:sub.mixed_repeated_krylov_eigh=oldrep;sub.owned_eigh_n320=oldleaf
 for _ in range(4):base(data);cand(data)
 torch.cuda.synchronize();bs=[];cs=[]
 for i in range(12):
  if i%2==0:(b,_)=run(data,base);(c,_)=run(data,cand)
  else:(c,_)=run(data,cand);(b,_)=run(data,base)
  bs.append(b);cs.append(c);print(f"pair={i} baseline={b:.4f} candidate={c:.4f} delta={c-b:+.4f}")
 _,out=run(data,cand);print(f"baseline_median={statistics.median(bs):.4f} candidate_median={statistics.median(cs):.4f} delta_median={statistics.median([c-b for b,c in zip(bs,cs)]):+.4f} check={check_implementation(data,out)}")
if __name__=="__main__":main()
