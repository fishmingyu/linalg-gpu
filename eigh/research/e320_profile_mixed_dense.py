"""Nested phase profile of the 248-row mixed512 dense specialist."""
from __future__ import annotations
import functools,torch
import submission as sub
from reference import generate_input
from research.benchmark_inputs import benchmark_input_seed
NAMES=("mixed_dense_fast","truncated_range_eigh","normalize_columns_","mixed_qr_active",
"owned_eigh_n320","_e146_direct_eigh320",
"_tensor_wy_backtransform_saved_","_e159_dense512_merge")
@torch.no_grad()
def main():
 data=generate_input(640,512,2,benchmark_input_seed(770001),"mixed");dense=data[sub.mixed_profile_masks(data)["dense"]].contiguous()
 sub.mixed_dense_fast(dense);torch.cuda.synchronize();rec=[];orig={};depth={"v":0}
 for name in NAMES:
  o=getattr(sub,name,None)
  if o is None:continue
  orig[name]=o
  @functools.wraps(o)
  def w(*args,__n=name,__o=o,**kw):
   a=torch.cuda.Event(True);b=torch.cuda.Event(True);d=depth["v"];depth["v"]+=1;a.record();r=__o(*args,**kw);b.record();depth["v"]-=1;rec.append((d,__n,tuple(args[0].shape) if args and hasattr(args[0],"shape") else None,a,b));return r
  setattr(sub,name,w)
 a=torch.cuda.Event(True);b=torch.cuda.Event(True);a.record();sub.mixed_dense_fast(dense);b.record();b.synchronize();print(f"count={dense.shape[0]} total={a.elapsed_time(b):.4f}")
 for d,n,s,a,b in rec:print(f"{'  '*d}{n:38s} shape={str(s):20s} {a.elapsed_time(b):8.4f} ms")
 for n,o in orig.items():setattr(sub,n,o)
if __name__=="__main__":main()
