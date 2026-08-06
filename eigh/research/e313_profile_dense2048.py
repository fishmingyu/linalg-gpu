"""Nested default-queue profile of the current dense2048 route."""
from __future__ import annotations
import functools, torch
import submission as sub
from reference import check_implementation,generate_input
from research.benchmark_inputs import benchmark_input_seed

NAMES=("_guarded_large_eigh","spectral_split_eigh_2048","spectral_split_fast_cholesky",
"_e189_fused_n1024_lanczos3","_e084_cholesky_orthonormalize512","cholesky_orthonormalize",
"_large_dense_owned_exact512_no_repair","dense_to_band32","_e214_band32_to_tridiagonal_n512",
"_e095_band32_backtransform","dense_panel_backtransform")

@torch.no_grad()
def main():
 data=generate_input(8,2048,1,benchmark_input_seed(224466),"dense")
 sub.custom_kernel(data); torch.cuda.synchronize(); records=[]; originals={}; depth={"v":0}
 for name in NAMES:
  original=getattr(sub,name,None)
  if original is None: continue
  originals[name]=original
  @functools.wraps(original)
  def wrapped(*args,__name=name,__original=original,**kwargs):
   a=torch.cuda.Event(True);b=torch.cuda.Event(True);d=depth["v"];depth["v"]+=1;a.record();out=__original(*args,**kwargs);b.record();depth["v"]-=1
   records.append((d,__name,tuple(args[0].shape) if args and hasattr(args[0],"shape") else None,a,b));return out
  setattr(sub,name,wrapped)
 a=torch.cuda.Event(True);b=torch.cuda.Event(True);a.record();out=sub.custom_kernel(data);b.record();b.synchronize()
 print(f"total_ms={a.elapsed_time(b):.4f} check={check_implementation(data,out)}")
 for d,n,s,x,y in records: print(f"{'  '*d}{n:42s} shape={str(s):22s} {x.elapsed_time(y):9.4f} ms")
 for n,o in originals.items():setattr(sub,n,o)
if __name__=="__main__":main()
