"""Remove or reorder redundant CQR before complete QR in clustered512."""
from __future__ import annotations
import statistics,torch
import submission as sub
from reference import check_implementation,generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache
@torch.no_grad()
def candidate(data,mode):
 old=torch.get_float32_matmul_precision();b,n,_=data.shape;rank=170;torch.set_float32_matmul_precision("high")
 low=sub.clustered_low_projector_512(data,rank=rank)
 if mode=="cqr_before":low=sub.cholesky_orthonormalize(low,passes=1,ridge=1e-6,inverse_precision="high")
 elif mode=="cqr192":
  coordinates=torch.eye(n,device=data.device).expand(b,-1,-1)[:,:,rank:192]
  low=sub._rankdef_cqr192(torch.cat((low,coordinates),dim=2),ridge=1e-6,gram_precision="highest")[:,:,:rank]
 elif mode=="normalize":low=sub.normalize_columns_(low)
 torch.set_float32_matmul_precision("highest");low=torch.baddbmm(low,data,low,beta=.5,alpha=-.5)
 if mode.startswith("purify"):
  for _ in range(int(mode.removeprefix("purify"))-1):
   low=torch.baddbmm(low,data,low,beta=.5,alpha=-.5)
 if mode=="cqr_after":low=sub.cholesky_orthonormalize(low,passes=1,ridge=1e-6,inverse_precision="high")
 vectors=sub._clustered_qr_active176(sub.clustered_pack_qr_seed176(low))
 values=torch.cat((-torch.ones((b,rank),device=data.device),torch.ones((b,n-rank),device=data.device)),1)
 torch.set_float32_matmul_precision(old);return vectors,values
def timed(fn,repeats=8):
 fn();torch.cuda.synchronize();s=[]
 for _ in range(repeats):
  clear_l2_cache();a=torch.cuda.Event(True);b=torch.cuda.Event(True);a.record();o=fn();b.record();b.synchronize();s.append(a.elapsed_time(b));del o
 return statistics.median(s),s
@torch.no_grad()
def main():
 mixed=generate_input(640,512,2,benchmark_input_seed(770001),"mixed");x=mixed[sub.mixed_profile_masks(mixed)["clustered"]].contiguous()
 for mode in ("cqr_before","cqr192","normalize","none","purify2","purify3","purify4","cqr_after"):
  fn=lambda m=mode:candidate(x,m);med,s=timed(fn);out=fn();print(f"mode={mode} ms={med:.4f} samples={s} check={check_implementation(x,out)}")
if __name__=="__main__":main()
