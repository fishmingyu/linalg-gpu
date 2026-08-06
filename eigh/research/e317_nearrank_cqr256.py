"""Route nearrank's two (b,1024,256) CQRs through the owned E084 asset."""
from __future__ import annotations
import statistics,torch
import submission as sub
from reference import check_implementation,generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache

def owned_cqr(matrix,**kwargs):
 if matrix.shape[-1]==256:
  return sub._e084_cholesky_orthonormalize256(matrix,**kwargs)
 return sub.cholesky_orthonormalize(matrix,**kwargs)
@torch.no_grad()
def candidate(data,mode:str):
 calls={"value":0}
 def selected(matrix,**kwargs):
  index=calls["value"]; calls["value"]+=1
  use_owned=(mode=="both") or (mode=="first" and index==0) or (mode=="second" and index==1)
  return owned_cqr(matrix,**kwargs) if use_owned else sub.cholesky_orthonormalize(matrix,**kwargs)
 return sub.nearrank1024_qr_candidate(
  data,qr_module=None,split_fn=sub.spectral_split_fast_cholesky,
  cholesky_fn=selected,
  compact_wy_fn=sub.compact_wy_orthogonalize_1024x384,
  low_precision_projector=False,low_precision_sign=True)
def timed(fn,repeats=5):
 fn();torch.cuda.synchronize();s=[]
 for _ in range(repeats):
  clear_l2_cache();a=torch.cuda.Event(True);b=torch.cuda.Event(True);a.record();o=fn();b.record();b.synchronize();s.append(a.elapsed_time(b));del o
 return statistics.median(s),s
@torch.no_grad()
def main():
 for declared in (770005,17,5907,99173,20260703):
  x=generate_input(60,1024,0,benchmark_input_seed(declared),"nearrank")
  modes=("none","first","second","both") if declared in (770005,17,5907) else ("first","second")
  for mode in modes:
   fn=lambda m=mode:candidate(x,m);med,s=timed(fn,repeats=3 if declared==770005 else 1);out=fn();good,msg=check_implementation(x,out)
   print(f"seed={declared} mode={mode} median={med:.4f} samples={s} check={good} {msg}")
if __name__=="__main__":main()
