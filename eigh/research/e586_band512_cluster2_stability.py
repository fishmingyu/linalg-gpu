"""E586: deterministic cluster2 control for the racy E214 cluster8 chase."""
from __future__ import annotations
import statistics,torch
import submission as sub
from reference import check_implementation,generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache

@torch.no_grad()
def cluster2(matrix):
 output=matrix.clone();reflectors=torch.zeros((matrix.shape[0],512,16,64),device=matrix.device)
 sub._e184_n512_cluster2_kernel().launch((matrix.shape[0]*2,1,1),(512,1,1),(output,reflectors));return output,reflectors

@torch.no_grad()
def band_solve(band):
 old=sub._e214_band32_to_tridiagonal_n512;sub._e214_band32_to_tridiagonal_n512=cluster2
 try:return sub._mixed512_owned_exact_packed(band[:0],band,0)[1]
 finally:sub._e214_band32_to_tridiagonal_n512=old

@torch.no_grad()
def parent(data,candidate=True):
 if not candidate:return sub.custom_kernel(data)
 old=sub._e214_band32_to_tridiagonal_n512;sub._e214_band32_to_tridiagonal_n512=cluster2
 try:return sub.custom_kernel(data)
 finally:sub._e214_band32_to_tridiagonal_n512=old

@torch.no_grad()
def main():
 data=generate_input(640,512,2,benchmark_input_seed(770001),"mixed");band=data[sub.mixed_profile_masks(data)["band"]].contiguous()
 for i in range(32):out=band_solve(band);torch.cuda.synchronize();print(i,check_implementation(band,out),flush=True)
 funcs={"production":lambda:parent(data,False),"cluster2":lambda:parent(data,True)}
 for f in funcs.values():f()
 torch.cuda.synchronize();samples={k:[] for k in funcs};outputs={};deltas=[]
 for pair in range(20):
  order=("production","cluster2") if pair%2==0 else ("cluster2","production");local={}
  for name in order:
   clear_l2_cache();a=torch.cuda.Event(True);b=torch.cuda.Event(True);a.record();outputs[name]=funcs[name]();b.record();b.synchronize();local[name]=a.elapsed_time(b);samples[name].append(local[name])
  deltas.append(local["cluster2"]-local["production"])
 for name in funcs:print(name,statistics.median(samples[name]),samples[name],check_implementation(data,outputs[name]),flush=True)
 print("delta",statistics.median(deltas),"faster",sum(x<0 for x in deltas),flush=True)
if __name__=="__main__":main()
