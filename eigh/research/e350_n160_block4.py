"""Block-4 Householder reduction for the dense512 n160 child leaf."""
from __future__ import annotations
import functools,statistics,torch
import submission as sub
from reference import check_implementation,generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache

SHARED=(160*161//2+2*4*160+160+32+2*4)*4
@functools.cache
def kernel(threads):
 group=4 if threads==640 else 2;warps=threads//32;pairs=16;rows=threads//pairs;name=f"e350_reduce160_b4_t{threads}"
 src=(sub._E185_N176_BLOCK4_REDUCE_SOURCE
  .replace("constexpr int N=176,TRI=N*(N+1)/2,B=4;","constexpr int N=160,TRI=N*(N+1)/2,B=4;")
  .replace(sub._E185_N176_BLOCK4_REDUCE_NAME,name)
  .replace("__launch_bounds__(768,1)",f"__launch_bounds__({threads},1)")
  .replace("total=tid<24?scratch[tid]:0.f",f"total=tid<{warps}?scratch[tid]:0.f")
  .replace("constexpr int G=4;",f"constexpr int G={group};")
  .replace("constexpr int PAIRS=16,ROWS=48;",f"constexpr int PAIRS={pairs},ROWS={rows};"))
 return sub.CUDAKernel(sub._fast_nvrtc_compile(src,name),name)
@torch.no_grad()
def reduce(data,threads):
 b=data.shape[0];saved=torch.empty_like(data);d=torch.empty(data.shape[:-1],device=data.device);e=torch.empty_like(d);timers=torch.empty((b,5),device=data.device,dtype=torch.int64)
 kernel(threads).launch((b,1,1),(threads,1,1),(data,saved,d,e,timers),shared_mem=SHARED);return saved,d,e,timers
@torch.no_grad()
def leaf(data,threads):
 b=data.shape[0];saved,d,e,t=reduce(data,threads);q=torch.empty_like(data);l=torch.empty_like(d)
 sub._e107_solve160_kernel().launch((b*2,1,1),(384,1,1),(saved,d,e,q,l,t),shared_mem=56*1024)
 return sub._tensor_wy_backtransform_saved_(q,saved),l
def timed(fn,repeats):
 fn();torch.cuda.synchronize();s=[];out=None
 for _ in range(repeats):
  clear_l2_cache();a=torch.cuda.Event(True);b=torch.cuda.Event(True);a.record();out=fn();b.record();b.synchronize();s.append(a.elapsed_time(b))
 return statistics.median(s),s,out
@torch.no_grad()
def main():
 x=generate_input(640,512,2,benchmark_input_seed(1029),"dense");orig=sub._e107_eigh160;cap={}
 def capture(data):cap["x"]=data;return orig(data)
 sub._e107_eigh160=capture
 try:sub.custom_kernel(x)
 finally:sub._e107_eigh160=orig
 leaves=cap["x"]
 med,s,_=timed(lambda:sub._e102_reduce160_kernel().launch((leaves.shape[0],1,1),(512,1,1),(leaves,torch.empty_like(leaves),torch.empty(leaves.shape[:-1],device='cuda'),torch.empty(leaves.shape[:-1],device='cuda'),torch.empty((leaves.shape[0],5),device='cuda',dtype=torch.int64)),shared_mem=56*1024),5);print(f"current_reduce={med:.4f} samples={s}")
 for threads in (512,640):
  med,s,_=timed(lambda t=threads:reduce(leaves,t),5);print(f"threads={threads} reduce={med:.4f} samples={s}",flush=True)
  sub._e107_eigh160=lambda data,t=threads:leaf(data,t)
  try:pm,ps,out=timed(lambda:sub.custom_kernel(x),9)
  finally:sub._e107_eigh160=orig
  print(f"threads={threads} parent={pm:.4f} samples={ps} check={check_implementation(x,out)}",flush=True)
if __name__=="__main__":main()
