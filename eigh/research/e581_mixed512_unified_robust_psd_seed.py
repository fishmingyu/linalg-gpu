"""E581: robust per-profile seeds followed by pooled active320 solve."""
from __future__ import annotations
import statistics,torch
import submission as sub
from reference import check_implementation,generate_input
from research.benchmark_inputs import benchmark_input_seed
import research.e578_mixed512_dense_psd_unified as e578
from utils import clear_l2_cache

@torch.no_grad()
def unified(dense,psd):
 previous=torch.get_float32_matmul_precision();torch.set_float32_matmul_precision("high")
 try:
  dense_basis=sub.normalize_columns_(dense@dense[:,:,:320])
  if psd.shape[0]:
   seed256=sub._e084_cholesky_orthonormalize256(psd[:,:,:256].contiguous(),passes=1,ridge=1e-6,final_ridge=1e-8)
   dominant=psd@seed256;eye=torch.eye(512,device=psd.device)
   psd_basis=torch.cat((dominant,eye[:,256:320].expand(psd.shape[0],-1,-1)),dim=2)
   basis=torch.cat((dense_basis,psd_basis),dim=0).contiguous();matrix=torch.cat((dense,psd),dim=0)
  else:basis=dense_basis.contiguous();matrix=dense
  complete=sub.mixed_qr_active(basis,complete=True,module=None);top,tail=complete[:,:,:320],complete[:,:,320:]
  projected=top.mT@matrix@top;rotation,top_values=sub.owned_eigh_n320(projected);top=top@rotation
  vectors,values=sub._e159_dense512_merge(top,tail,top_values)
  gram=vectors.mT@vectors;gram.mul_(-0.5);gram.diagonal(dim1=-2,dim2=-1).add_(1.5);vectors=vectors@gram
  return vectors,values
 finally:torch.set_float32_matmul_precision(previous)

@torch.no_grad()
def call(data):
 old=e578.UNIFIED_SOLVER;e578.UNIFIED_SOLVER=unified
 try:return e578.call(data)
 finally:e578.UNIFIED_SOLVER=old

@torch.no_grad()
def main():
 for declared in (770001,770042,770098,770212,771010,296465015172):
  data=generate_input(640,512,2,benchmark_input_seed(declared),"mixed");out=call(data);torch.cuda.synchronize();m=sub.mixed_profile_masks(data)
  print(declared,"parent",check_implementation(data,out),"dense",check_implementation(data[m["dense"]].contiguous(),(out[0][m["dense"]].contiguous(),out[1][m["dense"]].contiguous())),"psd",check_implementation(data[m["psd"]].contiguous(),(out[0][m["psd"]].contiguous(),out[1][m["psd"]].contiguous())),flush=True)
 data=generate_input(640,512,2,benchmark_input_seed(770001),"mixed");funcs={"production":lambda:sub.custom_kernel(data),"robust":lambda:call(data)}
 for f in funcs.values():f()
 torch.cuda.synchronize();samples={k:[] for k in funcs};outputs={};deltas=[]
 for pair in range(24):
  order=("production","robust") if pair%2==0 else ("robust","production");local={}
  for name in order:
   clear_l2_cache();a=torch.cuda.Event(True);b=torch.cuda.Event(True);a.record();outputs[name]=funcs[name]();b.record();b.synchronize();local[name]=a.elapsed_time(b);samples[name].append(local[name])
  deltas.append(local["robust"]-local["production"])
 for name in funcs:print(name,statistics.median(samples[name]),samples[name],check_implementation(data,outputs[name]),flush=True)
 print("delta",statistics.median(deltas),"faster",sum(x<0 for x in deltas),flush=True)
if __name__=="__main__":main()
