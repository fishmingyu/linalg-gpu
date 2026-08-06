"""Retile the n320 Householder reduction consistently below 1024 threads."""
from __future__ import annotations
import functools,statistics,torch
import submission as sub
from reference import check_implementation,generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache
@functools.cache
def kernel(threads):
 name=f"e323_reduce320_t{threads}";src=sub._e147_reduce320_source().replace(sub._E147_REDUCE320_NAME,name)
 # The production source is a compact generated string.  Retile every place
 # whose coverage depends on blockDim.x; merely launching fewer threads drops
 # rows from both A*v and the triangular rank-8 update.
 warps=threads//32
 group=1 if threads==512 else 2
 rows=threads//16
 src=src.replace("__launch_bounds__(1024,1)",f"__launch_bounds__({threads},1)")
 src=src.replace("constexpr int G=2;",f"constexpr int G={group};")
 src=src.replace("constexpr int PAIRS=16,ROWS=64;",f"constexpr int PAIRS=16,ROWS={rows};")
 src=src.replace("float total=tid<32?scratch[tid]:0.f;",f"float total=tid<{warps}?scratch[tid]:0.f;")
 src=src.replace("total=tid<32?scratch[tid]:0.f;",f"total=tid<{warps}?scratch[tid]:0.f;")
 return sub.CUDAKernel(sub._fast_nvrtc_compile(src,name),name)
@torch.no_grad()
def leaf(matrix,threads):
 b=matrix.shape[0];q=torch.empty_like(matrix);l=torch.empty((b,320),device=matrix.device);saved=torch.empty_like(matrix);d=torch.empty_like(l);off=torch.empty_like(l);timers=torch.empty((b,5),device=matrix.device,dtype=torch.int64)
 kernel(threads).launch((b,1,1),(threads,1,1),(matrix,saved,d,off,timers),shared_mem=sub._E147_REDUCE320_SHARED_BYTES)
 sub._e147_solve320_kernel().launch((b*2,1,1),(512,1,1),(saved,d,off,q,l,timers),shared_mem=sub._E147_SOLVE320_SHARED_BYTES)
 return sub._tensor_wy_backtransform_saved_(q,saved),l
def timed(fn,repeats=6):
 fn();torch.cuda.synchronize();s=[]
 for _ in range(repeats):
  clear_l2_cache();a=torch.cuda.Event(True);b=torch.cuda.Event(True);a.record();o=fn();b.record();b.synchronize();s.append(a.elapsed_time(b));del o
 return statistics.median(s),s
@torch.no_grad()
def main():
 x=generate_input(640,512,2,benchmark_input_seed(770001),"mixed");dense=x[sub.mixed_profile_masks(x)["dense"]].contiguous();b=dense.shape[0]
 basis=sub.normalize_columns_(dense@dense[:,:,:320]);eye=torch.eye(512,device=x.device).expand(b,-1,-1);seed=torch.empty((b,512,384),device=x.device);seed[:,:,:320]=basis;seed[:,:,320:]=eye[:,:,320:384];top=sub.mixed_qr_active(seed,complete=True,module=None)[:,:,:320];p=top.mT@dense@top
 refq,refl=leaf(p,1024)
 for t in (512,640,768,896,1024):
  fn=lambda t=t:leaf(p,t);med,s=timed(fn);q,l=fn();finite=bool(torch.isfinite(q).all() and torch.isfinite(l).all());diff=(q-refq).abs().nan_to_num().amax().item()
  print(f"threads={t} leaf_ms={med:.4f} samples={s} finite={finite} qdiff={diff:.3g}")
if __name__=="__main__":main()
