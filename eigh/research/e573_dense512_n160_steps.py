"""E573: repair rare dense512 n160 inverse-iteration collapse."""
from __future__ import annotations
import functools,statistics
import torch
import submission as sub
from reference import check_implementation,generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache

ORIGINAL=sub._e107_solve160_kernel

@functools.cache
def kernel(steps):
 name=f"e573_solve160_s{steps}"
 src=sub._e107_solve160_source().replace("step < 24",f"step < {steps}").replace(sub._E107_SOLVE160_NAME,name)
 src=sub._parallelize_n176_adjacent_mgs(src)
 if src.count("local_eigen += 16")!=1:raise RuntimeError("MGS template changed")
 src=src.replace("local_eigen += 16","local_eigen += 24",1)
 return sub.CUDAKernel(sub._fast_nvrtc_compile(src,name),name)

@torch.no_grad()
def call(data,steps=None):
 if steps is None:return sub.custom_kernel(data)
 old=sub._e107_solve160_kernel;sub._e107_solve160_kernel=lambda:kernel(steps)
 try:return sub.custom_kernel(data)
 finally:sub._e107_solve160_kernel=old

@torch.no_grad()
def main():
 failing=generate_input(640,512,2,benchmark_input_seed(1126),"dense")
 for steps in (20,21,22,23,24,26):
  out=call(failing,steps);torch.cuda.synchronize();print("failure",steps,check_implementation(failing,out),flush=True)
 actual=generate_input(640,512,2,benchmark_input_seed(1029),"dense")
 funcs={"production":lambda:call(actual)};funcs.update({f"s{s}":lambda s=s:call(actual,s) for s in (21,22,23,24)})
 for f in funcs.values():f()
 torch.cuda.synchronize();samples={k:[] for k in funcs};outputs={};order=tuple(funcs)
 for rep in range(12):
  seq=order if rep%2==0 else tuple(reversed(order))
  for name in seq:
   clear_l2_cache();a=torch.cuda.Event(True);b=torch.cuda.Event(True);a.record();outputs[name]=funcs[name]();b.record();b.synchronize();samples[name].append(a.elapsed_time(b))
 for name in funcs:print(name,statistics.median(samples[name]),samples[name],check_implementation(actual,outputs[name]),flush=True)
if __name__=="__main__":main()
