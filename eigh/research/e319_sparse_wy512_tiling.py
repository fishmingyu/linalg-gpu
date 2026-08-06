"""Tile/warp sweep for the E243 n512 sparse compact-WY replay."""
from __future__ import annotations
from contextlib import contextmanager
import statistics,torch
import submission as sub
from reference import check_implementation,generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache

@torch.no_grad()
def replay(vectors,refl,block_cols,replay_warps,factor_warps):
 b=vectors.shape[0];f=torch.empty((b,16,16,32,32),device=vectors.device)
 sub._e243_build_band32_sparse_wy_kernel[(b,16,16)](refl,f,num_warps=factor_warps,num_stages=1)
 out=vectors.clone();sub._e243_band32_sparse_wy_replay_kernel[(b,(512+block_cols-1)//block_cols)](
  out,refl,f,block_cols=block_cols,num_warps=replay_warps,num_stages=1);return out
def timed(fn,repeats=7):
 fn();torch.cuda.synchronize();s=[]
 for _ in range(repeats):
  clear_l2_cache();a=torch.cuda.Event(True);b=torch.cuda.Event(True);a.record();o=fn();b.record();b.synchronize();s.append(a.elapsed_time(b));del o
 return statistics.median(s),s
@contextmanager
def patched(config):
 old=sub._e243_band32_sparse_wy_replay
 sub._e243_band32_sparse_wy_replay=lambda q,r:replay(q,r,*config)
 try:yield
 finally:sub._e243_band32_sparse_wy_replay=old
@torch.no_grad()
def main():
 data=generate_input(640,512,2,benchmark_input_seed(770001),"mixed")
 band=data[sub.mixed_profile_masks(data)["band"]].contiguous()
 tri,refl=sub._e214_band32_to_tridiagonal_n512(band)
 q=torch.empty_like(band);l=torch.empty((band.shape[0],512),device=band.device);w=torch.empty_like(band)
 sub._e187_mixed_tridiag24_kernel().launch((band.shape[0],1,1),(512,1,1),(tri,q,l,w))
 q=sub._band16_repair_twisted512(q,l,gap=1e-4)
 configs=((32,4,4),(32,8,4),(64,4,4),(64,8,4),(64,8,8),(128,8,4))
 reference=sub._e243_band32_sparse_wy_replay(q,refl)
 for cfg in configs:
  fn=lambda c=cfg:replay(q,refl,*c);med,s=timed(fn);out=fn();diff=(out-reference).abs().amax().item()
  print(f"config={cfg} replay_ms={med:.4f} samples={s} maxdiff={diff:.3g}")
 for cfg in sorted(configs,key=lambda c:timed(lambda:replay(q,refl,*c),repeats=2)[0])[:2]:
  with patched(cfg):med,s=timed(lambda:sub.custom_kernel(data),repeats=5);out=sub.custom_kernel(data);good,msg=check_implementation(data,out)
  print(f"parent config={cfg} median={med:.4f} samples={s} check={good} {msg}")
if __name__=="__main__":main()
