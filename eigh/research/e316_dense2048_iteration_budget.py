"""Search root/child sign and range iteration budgets for dense2048."""
from __future__ import annotations
import statistics,torch
import submission as sub
from reference import check_implementation,generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache

@torch.no_grad()
def variant(data,root_range,child_sign,child_range,reorth=4,ridge_floor=0.0):
 def orth(matrix,**kwargs):
  if ridge_floor:
   kwargs["ridge"]=max(float(kwargs.get("ridge",0.0)),ridge_floor)
   kwargs["final_ridge"]=max(float(kwargs.get("final_ridge",0.0)),ridge_floor*1e-2)
  rank=matrix.shape[-1]
  if rank==1024:return sub.cholesky_orthonormalize(matrix,gram_precision="high",**kwargs)
  if rank==512:return sub._e084_cholesky_orthonormalize512(matrix,gram_precision="high",**kwargs)
  return sub.cholesky_orthonormalize(matrix,**kwargs)
 return sub.spectral_split_eigh_2048(
  data,sign_iterations=3,range_iterations=root_range,reorthogonalize_every=reorth,
  lanczos_steps=3,split_levels=2,child_sign_iterations=child_sign,
  child_range_iterations=child_range,child_lanczos_steps=3,child_boundary_width=0,
  boundary_width=0,newton_steps=1,rayleigh_values=True,low_precision_sign=True,
  asymmetric_high_iterations=1,asymmetric_direct_complement=False,
  asymmetric_normalize_high=False,orthogonalize_fn=orth,
  leaf_solver=sub._large_dense_owned_exact512_no_repair)
def timed(fn,repeats=3):
 fn();torch.cuda.synchronize();s=[]
 for _ in range(repeats):
  clear_l2_cache();a=torch.cuda.Event(True);b=torch.cuda.Event(True);a.record();o=fn();b.record();b.synchronize();s.append(a.elapsed_time(b));del o
 return statistics.median(s),s
@torch.no_grad()
def main():
 x=generate_input(8,2048,1,benchmark_input_seed(224466),"dense")
 for rr,cs,cr,reorth,ridge in ((8,5,8,4,0.0),(8,5,8,5,1e-4),(8,5,8,5,1e-3),(8,5,8,5,1e-2)):
  fn=lambda a=rr,b=cs,c=cr,d=reorth,e=ridge:variant(x,a,b,c,d,e)
  try:
   med,s=timed(fn);out=fn();good,msg=check_implementation(x,out)
   print(f"root_range={rr} child_sign={cs} child_range={cr} reorth={reorth} ridge={ridge} median={med:.4f} samples={s} check={good} {msg}")
  except Exception as error: print(f"reorth={reorth} ridge={ridge} failed={error}")
if __name__=="__main__":main()
