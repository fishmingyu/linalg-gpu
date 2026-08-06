"""Adapt the proven n176/n256 block-4 Householder reducer to n320."""
from __future__ import annotations
import functools,statistics,torch
import submission as sub
from reference import check_implementation,generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache
NAME="e325_reduce320_block4";SMEM=(320*321//2+2*4*320+320+32+2*4)*4
@functools.cache
def kernel():
 src=(sub._E185_N176_BLOCK4_REDUCE_SOURCE
  .replace("constexpr int N=176,TRI=N*(N+1)/2,B=4;","constexpr int N=320,TRI=N*(N+1)/2,B=4;")
  .replace("__launch_bounds__(768,1)","__launch_bounds__(1024,1)")
  .replace("float total=tid<24?scratch[tid]:0.f;","float total=tid<32?scratch[tid]:0.f;")
  .replace("total=tid<24?scratch[tid]:0.f;","total=tid<32?scratch[tid]:0.f;")
  .replace("constexpr int PAIRS=16,ROWS=48;","constexpr int PAIRS=16,ROWS=64;")
  .replace("constexpr int G=4;","constexpr int G=2;")
  .replace(sub._E185_N176_BLOCK4_REDUCE_NAME,NAME))
 return sub.CUDAKernel(sub._fast_nvrtc_compile(src,NAME),NAME)
@torch.no_grad()
def leaf(matrix):
 b=matrix.shape[0];q=torch.empty_like(matrix);l=torch.empty((b,320),device=matrix.device);saved=torch.empty_like(matrix);d=torch.empty_like(l);off=torch.empty_like(l);timers=torch.empty((b,5),device=matrix.device,dtype=torch.int64)
 kernel().launch((b,1,1),(1024,1,1),(matrix,saved,d,off,timers),shared_mem=SMEM)
 sub._e147_solve320_kernel().launch((b*2,1,1),(512,1,1),(saved,d,off,q,l,timers),shared_mem=sub._E147_SOLVE320_SHARED_BYTES)
 return sub._tensor_wy_backtransform_saved_(q,saved),l
def timed(fn,repeats=7):
 fn();torch.cuda.synchronize();s=[]
 for _ in range(repeats):
  clear_l2_cache();a=torch.cuda.Event(True);b=torch.cuda.Event(True);a.record();o=fn();b.record();b.synchronize();s.append(a.elapsed_time(b));del o
 return statistics.median(s),s
@torch.no_grad()
def main():
 x=generate_input(640,512,2,benchmark_input_seed(770001),"mixed");x=x[sub.mixed_profile_masks(x)["dense"]].contiguous();b=x.shape[0]
 basis=sub.normalize_columns_(x@x[:,:,:320]);eye=torch.eye(512,device=x.device).expand(b,-1,-1);seed=torch.empty((b,512,384),device=x.device);seed[:,:,:320]=basis;seed[:,:,320:]=eye[:,:,320:384];top=sub.mixed_qr_active(seed,complete=True,module=None)[:,:,:320];p=top.mT@x@top
 for name,fn in (("current",lambda:sub._e146_direct_eigh320(p)),("block4",lambda:leaf(p))):
  med,s=timed(fn);out=fn();print(f"{name} ms={med:.4f} samples={s} check={check_implementation(p,out)}")
if __name__=="__main__":main()
