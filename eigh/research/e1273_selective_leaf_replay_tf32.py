"""E1273: panel-level TF32 masks for leaf reflector replay."""
from contextlib import contextmanager
import argparse,hashlib,json,statistics
from pathlib import Path
import torch,triton
import submission as sub
from eval import _combine
from reference import check_implementation,generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache

ROOT=Path(__file__).resolve().parents[1]
EXPECTED="4b2395ed56c53c3ea06995ca958a4b1a8656fe34fa8e44917f9e8e7e82808ff4"
ORIGINAL=sub._tensor_wy_backtransform_saved_
LANES={
 "dense512":(160,640,512,2,1029,"dense",5),
 "lapack512":(128,640,512,0,780001,"lapack_dense_even_spectrum",4),
}
MASK=0;TARGET=0

@torch.no_grad()
def replay(vectors,saved,*,factor_warps=4,block_cols=64):
 batch,n,_=vectors.shape;pw=32;pt=(n-2+pw-1)//pw
 triangular=torch.empty((batch,pt,pw,pw),device=vectors.device,dtype=vectors.dtype)
 sub._householder_compact_t16_kernel[(batch,pt)](saved,triangular,n,pt,panel_width=pw,block_rows=32,num_warps=factor_warps,num_stages=2)
 for pid in range(pt-1,-1,-1):
  start=pid*pw;count=min(pw,n-2-start);active=start+1;rows=n-active
  sub._compact_wy_backtransform_kernel[(batch,triton.cdiv(n,block_cols))](
   vectors,saved,triangular,n,active,rows,n*n,start*n+active,n,count,0,pt*pw*pw,pid*pw*pw,
   panel_width=pw,masked_support=True,projection_stages=1,block_rows=32,block_cols=block_cols,
   use_tf32=n in (256,320) or (n==TARGET and bool(MASK&(1<<pid))),num_warps=4,num_stages=1)
 return vectors
@contextmanager
def patched(target,mask):
 global TARGET,MASK;TARGET,MASK=target,mask;sub._tensor_wy_backtransform_saved_=replay if mask else ORIGINAL
 try:yield
 finally:sub._tensor_wy_backtransform_saved_=ORIGINAL;TARGET=MASK=0
def matrix(spec,rot=None):
 _,b,n,c,s,k,_=spec;s=_combine(s,rot) if rot is not None else s
 return generate_input(b,n,c,benchmark_input_seed(s),k)
def parent(x,target,mask):
 with patched(target,mask):return sub.custom_kernel(x)
def elapsed(x,target,mask):
 clear_l2_cache();a,b=torch.cuda.Event(True),torch.cuda.Event(True);a.record();o=parent(x,target,mask);b.record();b.synchronize();v=float(a.elapsed_time(b));del o;return v
def paired(x,target,mask,pairs=8):
 parent(x,target,0);parent(x,target,mask);torch.cuda.synchronize();base=[];cand=[];delta=[]
 for i in range(pairs):
  local={}
  for m in ((0,mask) if not i&1 else (mask,0)):local[m]=elapsed(x,target,m)
  base.append(local[0]);cand.append(local[mask]);delta.append(local[0]-local[mask])
 return {"base_median_ms":statistics.median(base),"candidate_median_ms":statistics.median(cand),"paired_saving_median_ms":statistics.median(delta),"wins":sum(x>0 for x in delta),"pairs":pairs}
@torch.no_grad()
def main():
 p=argparse.ArgumentParser();p.add_argument("lane",choices=LANES);a=p.parse_args();spec=LANES[a.lane];target=spec[0];panels=spec[-1]
 digest=hashlib.sha256((ROOT/"submission.py").read_bytes()).hexdigest()
 if digest!=EXPECTED:raise RuntimeError(digest)
 x=matrix(spec);critical=matrix(spec,5);rows=[]
 for mask in range(1,1<<panels):
  c0=list(check_implementation(x,parent(x,target,mask)))
  c1=list(check_implementation(critical,parent(critical,target,mask))) if c0[0] else [False,"public failed"]
  timing=paired(x,target,mask) if c0[0] and c1[0] else None
  row={"mask":mask,"panels":[i for i in range(panels) if mask&(1<<i)],"public":c0,"rotation5":c1,"timing":timing};rows.append(row);print(json.dumps(row),flush=True)
 passing=[r for r in rows if r["timing"] and r["timing"]["paired_saving_median_ms"]>0]
 best=max(passing,key=lambda r:r["timing"]["paired_saving_median_ms"]) if passing else None
 rotations=[]
 if best:
  for rot in (3,11,17,29,42,67,123,5907,99173,20260703):
   y=matrix(spec,rot);c=list(check_implementation(y,parent(y,target,best["mask"])));rotations.append({"rotation":rot,"checker":c})
   if not c[0]:break
 result={"experiment":"E1273 selective leaf replay TF32","submission_sha256":digest,"lane":a.lane,"rows":rows,"best":best,"rotations":rotations,"submission_modified":False}
 (ROOT/f"results/e1273_{a.lane}.json").write_text(json.dumps(result,indent=2)+"\n");print(json.dumps({"best":best,"rotations":rotations},indent=2),flush=True)
if __name__=="__main__":main()
