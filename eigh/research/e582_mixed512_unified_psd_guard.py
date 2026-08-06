"""E582: exact PSD orthogonality guard around E578 unified scheduler."""
from __future__ import annotations
import statistics,torch
import submission as sub
from reference import check_implementation,generate_input
from research.benchmark_inputs import benchmark_input_seed
import research.e578_mixed512_dense_psd_unified as e578
from utils import clear_l2_cache

SEEDS=(770001,770042,770098,770212,771010,296465015172)

@torch.no_grad()
def call(data):
 old=e578.PSD_GUARD;e578.PSD_GUARD=True
 try:return e578.call(data)
 finally:e578.PSD_GUARD=old

@torch.no_grad()
def main():
 for declared in SEEDS:
  data=generate_input(640,512,2,benchmark_input_seed(declared),"mixed");out=call(data);torch.cuda.synchronize();m=sub.mixed_profile_masks(data)["psd"]
  print(declared,"psd",check_implementation(data[m].contiguous(),(out[0][m].contiguous(),out[1][m].contiguous())),"parent",check_implementation(data,out),flush=True)
 data=generate_input(640,512,2,benchmark_input_seed(770001),"mixed");funcs={"production":lambda:sub.custom_kernel(data),"guarded":lambda:call(data)}
 for f in funcs.values():f()
 torch.cuda.synchronize();samples={k:[] for k in funcs};outputs={};deltas=[]
 for pair in range(24):
  order=("production","guarded") if pair%2==0 else ("guarded","production");local={}
  for name in order:
   clear_l2_cache();a=torch.cuda.Event(True);b=torch.cuda.Event(True);a.record();outputs[name]=funcs[name]();b.record();b.synchronize();local[name]=a.elapsed_time(b);samples[name].append(local[name])
  deltas.append(local["guarded"]-local["production"])
 for name in funcs:print(name,statistics.median(samples[name]),samples[name],check_implementation(data,outputs[name]),flush=True)
 print("delta",statistics.median(deltas),"faster",sum(x<0 for x in deltas),flush=True)
if __name__=="__main__":main()
