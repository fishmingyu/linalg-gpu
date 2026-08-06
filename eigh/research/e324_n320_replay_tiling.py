"""Tile sweep for packed Householder compact-WY replay at n320/b248."""
from __future__ import annotations
import statistics,torch,triton
import submission as sub
from reference import generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache
@torch.no_grad()
def replay(vectors,saved,block_cols,warps,block_rows,stages):
 b,n,_=vectors.shape;pw=32;pt=(n-2+pw-1)//pw;tri=torch.empty((b,pt,pw,pw),device=vectors.device)
 sub._householder_compact_t16_kernel[(b,pt)](saved,tri,n,pt,panel_width=pw,block_rows=32,num_warps=4,num_stages=2)
 out=vectors.clone()
 for pid in range(pt-1,-1,-1):
  ps=pid*pw;pc=min(pw,n-2-ps);active=ps+1;rows=n-active
  sub._compact_wy_backtransform_kernel[(b,triton.cdiv(n,block_cols))](
   out,saved,tri,n,active,rows,n*n,ps*n+active,n,pc,0,pt*pw*pw,pid*pw*pw,
   panel_width=pw,masked_support=True,projection_stages=stages,block_rows=block_rows,
   block_cols=block_cols,num_warps=warps,num_stages=stages)
 return out
def timed(fn,repeats=8):
 fn();torch.cuda.synchronize();s=[]
 for _ in range(repeats):
  clear_l2_cache();a=torch.cuda.Event(True);b=torch.cuda.Event(True);a.record();o=fn();b.record();b.synchronize();s.append(a.elapsed_time(b));del o
 return statistics.median(s),s
@torch.no_grad()
def main():
 x=generate_input(640,512,2,benchmark_input_seed(770001),"mixed");x=x[sub.mixed_profile_masks(x)["dense"]].contiguous();b=x.shape[0]
 basis=sub.normalize_columns_(x@x[:,:,:320]);eye=torch.eye(512,device=x.device).expand(b,-1,-1);seed=torch.empty((b,512,384),device=x.device);seed[:,:,:320]=basis;seed[:,:,320:]=eye[:,:,320:384];top=sub.mixed_qr_active(seed,complete=True,module=None)[:,:,:320];p=top.mT@x@top
 q,l=sub._e146_direct_eigh320(p);saved=torch.empty_like(p);d=torch.empty((b,320),device=x.device);off=torch.empty_like(d);timers=torch.empty((b,5),device=x.device,dtype=torch.int64)
 sub._e147_reduce320_kernel().launch((b,1,1),(1024,1,1),(p,saved,d,off,timers),shared_mem=sub._E147_REDUCE320_SHARED_BYTES)
 raw=torch.empty_like(p);sub._e147_solve320_kernel().launch((b*2,1,1),(512,1,1),(saved,d,off,raw,l,timers),shared_mem=sub._E147_SOLVE320_SHARED_BYTES)
 ref=sub._tensor_wy_backtransform_saved_(raw.clone(),saved)
 for cfg in ((32,4,32,1),(64,4,32,1),(64,8,32,1),(128,8,32,1),(64,4,64,1),(64,8,64,1)):
  fn=lambda c=cfg:replay(raw,saved,*c);med,s=timed(fn);out=fn();diff=(out-ref).abs().amax().item();print(f"cfg={cfg} ms={med:.4f} samples={s} diff={diff:.3g}")
if __name__=="__main__":main()
