"""Packed n128 POTRF panel sweep on the complete LAPACK parent."""
from __future__ import annotations
import functools,statistics,torch
import submission as sub
from reference import check_implementation,generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache
@functools.cache
def kernel(panel):
 name=f"e348_potrf128_p{panel}";src=(sub._N160_PACKED_FULL_CHOLESKY_SOURCE.replace("constexpr int N = 160;","constexpr int N = 128;").replace("constexpr int PANEL = 16;",f"constexpr int PANEL = {panel};").replace("potrf160_packed_shared_full_output",name).replace("right_trsm160_packed_block16_rows32",f"e348_unused_p{panel}"))
 return sub.CUDAKernel(sub._fast_nvrtc_compile(src,name),name)
def timed(fn,repeats=9):
 fn();torch.cuda.synchronize();s=[];out=None
 for _ in range(repeats):
  clear_l2_cache();a=torch.cuda.Event(True);b=torch.cuda.Event(True);a.record();out=fn();b.record();b.synchronize();s.append(a.elapsed_time(b))
 return statistics.median(s),s,out
@torch.no_grad()
def main():
 x=generate_input(640,512,0,benchmark_input_seed(780001),"lapack_dense_even_spectrum");orig=sub._e095_potrf128_kernel
 for panel in (8,16,32):
  sub._e095_potrf128_kernel=lambda p=panel:kernel(p)
  try:med,s,out=timed(lambda:sub.custom_kernel(x))
  finally:sub._e095_potrf128_kernel=orig
  print(f"panel={panel} median={med:.4f} samples={s} check={check_implementation(x,out)}",flush=True)
if __name__=="__main__":main()
