"""Check padded n192 CQR across mixed-small and homogeneous-large batches."""
from __future__ import annotations
import statistics,torch
import submission as sub
from reference import check_implementation,generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.e332_clustered_cqr_order import candidate
from utils import clear_l2_cache
def timed(fn,repeats=7):
 fn();torch.cuda.synchronize();s=[]
 for _ in range(repeats):
  clear_l2_cache();a=torch.cuda.Event(True);b=torch.cuda.Event(True);a.record();o=fn();b.record();b.synchronize();s.append(a.elapsed_time(b));del o
 return statistics.median(s),s
@torch.no_grad()
def main():
 mixed=generate_input(640,512,2,benchmark_input_seed(770001),"mixed");small=mixed[sub.mixed_profile_masks(mixed)["clustered"]].contiguous()
 large=generate_input(640,512,0,benchmark_input_seed(770004),"clustered")
 for label,x in (("mixed35",small),("homogeneous640",large)):
  for mode in ("cqr_before","cqr192"):
   fn=lambda m=mode,x=x:candidate(x,m);med,s=timed(fn,7 if label=="mixed35" else 5);out=fn();print(f"{label} mode={mode} ms={med:.4f} samples={s} check={check_implementation(x,out)}")
if __name__=="__main__":main()
