"""Use half2 only for one selected LAPACK child CQR128 solve."""
from __future__ import annotations
import statistics,torch
import submission as sub
from reference import check_implementation,generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.e277_half2_trsm import solve as half2_solve
from utils import clear_l2_cache

@torch.no_grad()
def half2_cqr(matrix):
 gram=matrix.mT@matrix;lower=torch.empty_like(gram)
 sub._e095_potrf128_kernel().launch((matrix.shape[0],1,1),(256,1,1),(gram,lower,matrix.shape[0],1e-6),shared_mem=(sub._E095_N128_TRI+1)*4)
 return half2_solve(matrix,lower)

def timed(fn,repeats=7):
 fn();torch.cuda.synchronize();s=[];out=None
 for _ in range(repeats):
  clear_l2_cache();a=torch.cuda.Event(True);b=torch.cuda.Event(True);a.record();out=fn();b.record();b.synchronize();s.append(a.elapsed_time(b))
 return statistics.median(s),s,out

@torch.no_grad()
def main():
 x=generate_input(640,512,0,benchmark_input_seed(780001),"lapack_dense_even_spectrum");original=sub._lapack_child_cqr128
 for selected in (None,0,1,2):
  state={"i":0}
  def wrapped(matrix,sel=selected):
   index=state["i"]%3;state["i"]+=1
   return half2_cqr(matrix) if index==sel else original(matrix)
  sub._lapack_child_cqr128=wrapped
  try:med,s,out=timed(lambda:sub.custom_kernel(x),7)
  finally:sub._lapack_child_cqr128=original
  print(f"selected={selected} median={med:.4f} samples={s} check={check_implementation(x,out)}",flush=True)
if __name__=="__main__":main()
