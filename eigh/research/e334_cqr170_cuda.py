"""Exact-rank n170 owned POTRF/TRSM for clustered512 CQR."""
from __future__ import annotations
import functools,statistics,torch
import submission as sub
from reference import check_implementation,generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache
POTRF="e334_potrf170";TRSM="e334_trsm170";TRI=170*171//2
@functools.cache
def potrf_kernel():
 src=(sub._N160_PACKED_FULL_CHOLESKY_SOURCE.replace("constexpr int N = 160;","constexpr int N = 170;")
  .replace("const int end = panel + PANEL;","const int end = min(panel + PANEL, N);")
  .replace("const int column = panel + column_offset;\n        float diagonal", "const int column = panel + column_offset;\n        if (column >= N) break;\n        float diagonal")
  .replace("potrf160_packed_shared_full_output",POTRF).replace("right_trsm160_packed_block16_rows32","e334_unused"))
 return sub.CUDAKernel(sub._fast_nvrtc_compile(src,POTRF),POTRF)
@functools.cache
def trsm_kernel():
 src=(sub._N160_FULL_CHOLESKY_SOURCE.replace("constexpr int N = 160;","constexpr int N = 170;")
  .replace("right_trsm160_block16_rows32",TRSM))
 return sub.CUDAKernel(sub._fast_nvrtc_compile(src,TRSM),TRSM)
@torch.no_grad()
def cqr(matrix):
 old=torch.get_float32_matmul_precision();torch.set_float32_matmul_precision("highest");g=matrix.mT@matrix;torch.set_float32_matmul_precision(old)
 b=matrix.shape[0];lower=torch.empty_like(g);potrf_kernel().launch((b,1,1),(256,1,1),(g,lower,b,1e-6),shared_mem=(TRI+1)*4)
 out=torch.empty_like(matrix);trsm_kernel().launch((b,(matrix.shape[1]+31)//32,1),(256,1,1),(matrix,lower,out,b,matrix.shape[1]),shared_mem=170*33*4);return out
@torch.no_grad()
def candidate(data,custom):
 old=torch.get_float32_matmul_precision();b,n,_=data.shape;rank=170;torch.set_float32_matmul_precision("high");low=sub.clustered_low_projector_512(data,rank=rank)
 low=cqr(low) if custom else sub.cholesky_orthonormalize(low,passes=1,ridge=1e-6,inverse_precision="high")
 torch.set_float32_matmul_precision("highest");low=torch.baddbmm(low,data,low,beta=.5,alpha=-.5)
 q=sub._clustered_qr_active176(sub.clustered_pack_qr_seed176(low));l=torch.cat((-torch.ones((b,rank),device=data.device),torch.ones((b,n-rank),device=data.device)),1);torch.set_float32_matmul_precision(old);return q,l
def timed(fn,repeats):
 fn();torch.cuda.synchronize();s=[]
 for _ in range(repeats):
  a=torch.cuda.Event(True);b=torch.cuda.Event(True);a.record();o=fn();b.record();b.synchronize();s.append(a.elapsed_time(b));del o
 return statistics.median(s),s
@torch.no_grad()
def main():
 mixed=generate_input(640,512,2,benchmark_input_seed(770001),"mixed");small=mixed[sub.mixed_profile_masks(mixed)["clustered"]].contiguous();large=generate_input(640,512,0,benchmark_input_seed(770004),"clustered")
 for label,x in (("small",small),("large",large)):
  for custom in (False,True):
   fn=lambda x=x,c=custom:candidate(x,c);med,s=timed(fn,8 if label=="small" else 5);out=fn();print(f"{label} custom={custom} ms={med:.4f} samples={s} check={check_implementation(x,out)}")
if __name__=="__main__":main()
