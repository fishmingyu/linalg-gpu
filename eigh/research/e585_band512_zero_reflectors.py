"""E585: zero E214 reflector padding before sparse-WY replay."""
from __future__ import annotations
import statistics,torch
import submission as sub
from reference import check_implementation,generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache

ORIGINAL=sub._e214_band32_to_tridiagonal_n512

@torch.no_grad()
def zero_reduce(matrix):
 output=matrix.clone();reflectors=torch.zeros((matrix.shape[0],512,16,64),device=matrix.device,dtype=torch.float32)
 sub._e214_n512_cluster8_kernel().launch((matrix.shape[0]*8,1,1),(512,1,1),(output,reflectors));return output,reflectors

@torch.no_grad()
def call(data,candidate=True):
 if not candidate:return sub.custom_kernel(data)
 old=sub._e214_band32_to_tridiagonal_n512;sub._e214_band32_to_tridiagonal_n512=zero_reduce
 try:return sub.custom_kernel(data)
 finally:sub._e214_band32_to_tridiagonal_n512=old

@torch.no_grad()
def main():
 data=generate_input(640,512,2,benchmark_input_seed(770001),"mixed");band=data[sub.mixed_profile_masks(data)["band"]].contiguous()
 for i in range(32):
  empty=band[:0];dense,bo=sub._mixed512_owned_exact_packed(empty,band,0) if False else ((None,None),(None,None))
  old=sub._e214_band32_to_tridiagonal_n512;sub._e214_band32_to_tridiagonal_n512=zero_reduce
  try:_,out=sub._mixed512_owned_exact_packed(empty,band,0)
  finally:sub._e214_band32_to_tridiagonal_n512=old
  torch.cuda.synchronize();print(i,check_implementation(band,out),flush=True)
 funcs={"production":lambda:call(data,False),"zero":lambda:call(data,True)}
 for f in funcs.values():f()
 torch.cuda.synchronize();samples={k:[] for k in funcs};outputs={};deltas=[]
 for pair in range(24):
  order=("production","zero") if pair%2==0 else ("zero","production");local={}
  for name in order:
   clear_l2_cache();a=torch.cuda.Event(True);b=torch.cuda.Event(True);a.record();outputs[name]=funcs[name]();b.record();b.synchronize();local[name]=a.elapsed_time(b);samples[name].append(local[name])
  deltas.append(local["zero"]-local["production"])
 for name in funcs:print(name,statistics.median(samples[name]),samples[name],check_implementation(data,outputs[name]),flush=True)
 print("delta",statistics.median(deltas),"faster",sum(x<0 for x in deltas),flush=True)
if __name__=="__main__":main()
