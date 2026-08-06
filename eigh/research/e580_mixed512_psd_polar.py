"""E580: route-local IEEE polar repair for E578 PSD outputs."""
from __future__ import annotations
import statistics,torch
import submission as sub
from reference import check_implementation,generate_input
from research.benchmark_inputs import benchmark_input_seed
import research.e578_mixed512_dense_psd_unified as e578
from utils import clear_l2_cache

SEEDS=(770042,770098,770212,771010,296465015172)

@torch.no_grad()
def candidate(data,steps):
 old=e578.PSD_NEWTON_STEPS;e578.PSD_NEWTON_STEPS=steps
 try:return e578.call(data)
 finally:e578.PSD_NEWTON_STEPS=old

@torch.no_grad()
def main():
 for steps in (1,2,3):
  for declared in SEEDS:
   data=generate_input(640,512,2,benchmark_input_seed(declared),"mixed");out=candidate(data,steps);torch.cuda.synchronize();m=sub.mixed_profile_masks(data)["psd"]
   print(steps,declared,"psd",check_implementation(data[m].contiguous(),(out[0][m].contiguous(),out[1][m].contiguous())),"parent",check_implementation(data,out),flush=True)
 actual=generate_input(640,512,2,benchmark_input_seed(770001),"mixed")
 funcs={"production":lambda:sub.custom_kernel(actual),"unified":lambda:candidate(actual,0),"polar1":lambda:candidate(actual,1),"polar2":lambda:candidate(actual,2)}
 for f in funcs.values():f()
 torch.cuda.synchronize();samples={k:[] for k in funcs};outputs={};order=tuple(funcs)
 for rep in range(16):
  seq=order if rep%2==0 else tuple(reversed(order))
  for name in seq:
   clear_l2_cache();a=torch.cuda.Event(True);b=torch.cuda.Event(True);a.record();outputs[name]=funcs[name]();b.record();b.synchronize();samples[name].append(a.elapsed_time(b))
 for name in funcs:print(name,statistics.median(samples[name]),samples[name],check_implementation(actual,outputs[name]),flush=True)
if __name__=="__main__":main()
