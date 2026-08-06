"""Rotation fuzz and margin sweep for repeated oversampling width."""
from __future__ import annotations
import statistics,torch
import submission as sub
from reference import check_implementation,generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache
def timed(fn,repeats=5):
 fn();torch.cuda.synchronize();s=[]
 for _ in range(repeats):
  clear_l2_cache();a=torch.cuda.Event(True);b=torch.cuda.Event(True);a.record();o=fn();b.record();b.synchronize();s.append(a.elapsed_time(b));del o
 return statistics.median(s),s
@torch.no_grad()
def main():
 for seed in (770001,17,5907,99173,20260703,314159,675891):
  data=generate_input(640,512,2,benchmark_input_seed(seed),"mixed");rep=data[sub.mixed_profile_masks(data)["repeated"]].contiguous()
  for width in (64,68,72,76):
   fn=lambda w=width:sub.mixed_repeated_krylov_eigh(rep,seed_width=w)
   if seed==770001:med,s=timed(fn);timing=f" ms={med:.4f} samples={s}"
   else:timing=""
   out=fn();good,msg=check_implementation(rep,out);print(f"seed={seed} count={rep.shape[0]} width={width}{timing} check={good} {msg}")
if __name__=="__main__":main()
