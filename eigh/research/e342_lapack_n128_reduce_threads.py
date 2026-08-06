"""CTA-width sweep for the B4 n128 Householder reduction."""

from __future__ import annotations
import functools, statistics, torch
import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.e340_lapack_leaf_steps import solve
from utils import clear_l2_cache

@functools.cache
def kernel(threads):
    group=threads//128; warps=threads//32; pairs=16 if threads>=512 else 8
    rows=threads//pairs; name=f"e342_reduce128_t{threads}"
    src=(sub._E185_N176_BLOCK4_REDUCE_SOURCE
      .replace("constexpr int N=176,TRI=N*(N+1)/2,B=4;","constexpr int N=128,TRI=N*(N+1)/2,B=4;")
      .replace(sub._E185_N176_BLOCK4_REDUCE_NAME,name)
      .replace("__launch_bounds__(768,1)",f"__launch_bounds__({threads},1)")
      .replace("total=tid<24?scratch[tid]:0.f",f"total=tid<{warps}?scratch[tid]:0.f")
      .replace("constexpr int G=4;",f"constexpr int G={group};")
      .replace("constexpr int PAIRS=16,ROWS=48;",f"constexpr int PAIRS={pairs},ROWS={rows};"))
    return sub.CUDAKernel(sub._fast_nvrtc_compile(src,name),name)

@torch.no_grad()
def reduce(data,threads):
    b=data.shape[0];saved=torch.empty_like(data);d=torch.empty(data.shape[:-1],device=data.device);e=torch.empty_like(d);timers=torch.empty((b,5),device=data.device,dtype=torch.int64)
    kernel(threads).launch((b,1,1),(threads,1,1),(data,saved,d,e,timers),shared_mem=sub._E196_N128_REDUCE_SHARED_BYTES)
    return saved,d,e,timers

@torch.no_grad()
def leaf(data,threads):
    saved,d,e,t=reduce(data,threads);q,l=solve(d,e,t,18);return sub._tensor_wy_backtransform_saved_(q,saved),l

def timed(fn,repeats):
    fn();torch.cuda.synchronize();s=[];out=None
    for _ in range(repeats):
      clear_l2_cache();a=torch.cuda.Event(True);b=torch.cuda.Event(True);a.record();out=fn();b.record();b.synchronize();s.append(a.elapsed_time(b))
    return statistics.median(s),s,out

@torch.no_grad()
def main():
    x=generate_input(640,512,0,benchmark_input_seed(780001),"lapack_dense_even_spectrum");orig=sub._e196_lapack_n128_leaf_eigh;cap={}
    def capture(data):
      if "x" not in cap or data.shape[0]>cap["x"].shape[0]:cap["x"]=data
      return orig(data)
    sub._e196_lapack_n128_leaf_eigh=capture
    try:sub.custom_kernel(x)
    finally:sub._e196_lapack_n128_leaf_eigh=orig
    leaves=cap["x"]
    for threads in (256,512,1024):
      med,s,_=timed(lambda t=threads:reduce(leaves,t),5);print(f"threads={threads} reduce={med:.4f} samples={s}",flush=True)
      sub._e196_lapack_n128_leaf_eigh=lambda data,t=threads:leaf(data,t)
      try:pm,ps,out=timed(lambda:sub.custom_kernel(x),7)
      finally:sub._e196_lapack_n128_leaf_eigh=orig
      print(f"threads={threads} parent={pm:.4f} samples={ps} check={check_implementation(x,out)}",flush=True)

if __name__=="__main__":main()
