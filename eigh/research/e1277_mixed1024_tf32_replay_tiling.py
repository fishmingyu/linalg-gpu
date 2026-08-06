"""E1277: retile the promoted mixed1024 TF32 dense-panel replay."""
from contextlib import contextmanager
import hashlib,json,statistics
from pathlib import Path
import torch,triton
import submission as sub
from eval import _combine
from reference import check_implementation,generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache

ROOT=Path(__file__).resolve().parents[1]
EXPECTED="83e7872e28fd352a63c07a9ab69e2e240c0bd2706a4d773f4778ff3319a3d889"
OUTPUT=ROOT/"results/e1277_mixed1024_tf32_replay_tiling.json"
ORIGINAL=sub.dense_panel_backtransform;CAPTURE=None;CONFIG=None

@torch.no_grad()
def replay(q,panels,cfg):
 bc,br,nw,ps,ns=cfg;n=q.shape[-1]
 for active,panel,t in reversed(panels):
  rows=n-active
  sub._compact_wy_backtransform_kernel[(q.shape[0],triton.cdiv(n,bc))](
   q,panel,t,n,active,rows,panel.stride(0),0,panel.stride(2),32,0,t.stride(0),0,
   panel_width=32,masked_support=False,projection_stages=ps,block_rows=br,block_cols=bc,
   use_tf32=True,num_warps=nw,num_stages=ns)
 return q
@torch.no_grad()
def wrapper(q,panels,*,precision="high"):
 global CAPTURE
 if precision!="tf32" or q.shape[-1]!=1024:return ORIGINAL(q,panels,precision=precision)
 if CAPTURE is not None and CAPTURE=="request":CAPTURE=(q.clone(),panels)
 return replay(q,panels,CONFIG) if CONFIG is not None else ORIGINAL(q,panels,precision=precision)
@contextmanager
def patched(cfg=None,capture=False):
 global CONFIG,CAPTURE;CONFIG=cfg;CAPTURE="request" if capture else None;sub.dense_panel_backtransform=wrapper
 try:yield
 finally:sub.dense_panel_backtransform=ORIGINAL;CONFIG=None
def matrix(rot=None):
 seed=770002 if rot is None else _combine(770002,rot)
 return generate_input(60,1024,2,benchmark_input_seed(seed),"mixed")
def parent(x,cfg=None,capture=False):
 with patched(cfg,capture):return sub.custom_kernel(x)
def elapsed(fn):
 clear_l2_cache();a,b=torch.cuda.Event(True),torch.cuda.Event(True);a.record();o=fn();b.record();b.synchronize();v=float(a.elapsed_time(b));del o;return v
def stage_timing(q,panels,cfg,repeats=7):
 work=torch.empty_like(q);values=[]
 replay(work,panels,cfg);torch.cuda.synchronize()
 for _ in range(repeats):
  clear_l2_cache();work.copy_(q);a,b=torch.cuda.Event(True),torch.cuda.Event(True);a.record();replay(work,panels,cfg);b.record();b.synchronize();values.append(float(a.elapsed_time(b)))
 return statistics.median(values)
def paired(x,cfg,pairs=12):
 parent(x);parent(x,cfg);torch.cuda.synchronize();base=[];cand=[];delta=[]
 for i in range(pairs):
  local={}
  for key,c in ((0,None),(1,cfg)) if not i&1 else ((1,cfg),(0,None)):local[key]=elapsed(lambda c=c:parent(x,c))
  base.append(local[0]);cand.append(local[1]);delta.append(local[0]-local[1])
 return {"base_median_ms":statistics.median(base),"candidate_median_ms":statistics.median(cand),"paired_saving_median_ms":statistics.median(delta),"wins":sum(v>0 for v in delta),"pairs":pairs}
@torch.no_grad()
def main():
 digest=hashlib.sha256((ROOT/"submission.py").read_bytes()).hexdigest()
 if digest!=EXPECTED:raise RuntimeError(digest)
 x=matrix();parent(x,capture=True);q,panels=CAPTURE
 configs=[(bc,br,nw,2,2) for bc in (16,32,64,128) for br in (16,32,64) for nw in (2,4,8)]
 configs +=[(32,32,4,ps,ns) for ps in (1,2,3) for ns in (1,2,3)]
 configs=list(dict.fromkeys(configs));stage=[]
 for cfg in configs:
  try:ms=stage_timing(q,panels,cfg);row={"config":cfg,"stage_ms":ms}
  except Exception as exc:row={"config":cfg,"error":str(exc)[:300]}
  stage.append(row);print(json.dumps(row),flush=True)
 valid=sorted((r for r in stage if "stage_ms" in r),key=lambda r:r["stage_ms"])
 current=(32,32,4,2,2);selected=[]
 for row in valid:
  if tuple(row["config"])!=current:selected.append(tuple(row["config"]))
  if len(selected)==6:break
 parents=[]
 for cfg in selected:
  out=parent(x,cfg);check=list(check_implementation(x,out));timing=paired(x,cfg) if check[0] else None
  row={"config":cfg,"checker":check,"timing":timing};parents.append(row);print(json.dumps(row),flush=True)
 passing=[r for r in parents if r["checker"][0] and r["timing"]["paired_saving_median_ms"]>0]
 best=max(passing,key=lambda r:r["timing"]["paired_saving_median_ms"]) if passing else None
 rotations=[]
 if best:
  cfg=tuple(best["config"])
  for rot in (17,5907,99173,20260703,3,5,11,42,123,1729):
   y=matrix(rot);c=list(check_implementation(y,parent(y,cfg)));rotations.append({"rotation":rot,"checker":c})
   if not c[0]:break
 result={"experiment":"E1277 mixed1024 TF32 replay tiling","submission_sha256":digest,"stage":stage,"parents":parents,"best":best,"rotations":rotations,"submission_modified":False}
 result["decision"]="PROMOTE" if best and len(rotations)==10 and all(r["checker"][0] for r in rotations) else "NO_GO"
 OUTPUT.write_text(json.dumps(result,indent=2)+"\n");print(json.dumps({"best":best,"rotations":rotations},indent=2),flush=True)
if __name__=="__main__":main()
