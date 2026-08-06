"""E1271: mixed512 exact dense replay in TF32, optionally repaired by Newton."""

from contextlib import contextmanager
import hashlib,json,statistics
from pathlib import Path
import torch
import submission as sub
from eval import _combine
from reference import check_implementation,generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache

ROOT=Path(__file__).resolve().parents[1]
EXPECTED="4b2395ed56c53c3ea06995ca958a4b1a8656fe34fa8e44917f9e8e7e82808ff4"
OUTPUT=ROOT/"results/e1271_mixed512_tf32_replay_newton.json"
ORIGINAL=sub.dense_panel_backtransform
MODE="base"

@torch.no_grad()
def wrapper(q,panels,*,precision="high"):
 if MODE=="base" or precision!="highest" or q.shape[-1]!=512:
  return ORIGINAL(q,panels,precision=precision)
 q=ORIGINAL(q,panels,precision="tf32")
 if MODE!="tf32":
  previous=torch.get_float32_matmul_precision()
  torch.set_float32_matmul_precision("highest" if MODE=="tf32_newton_highest" else "high")
  gram=q.mT@q;gram.mul_(-0.5);gram.diagonal(dim1=-2,dim2=-1).add_(1.5);q=q@gram
  torch.set_float32_matmul_precision(previous)
 return q

@contextmanager
def patched(mode):
 global MODE;MODE=mode;sub.dense_panel_backtransform=ORIGINAL if mode=="base" else wrapper
 try:yield
 finally:sub.dense_panel_backtransform=ORIGINAL;MODE="base"

def matrix(rot=None):
 seed=770001 if rot is None else _combine(770001,rot)
 return generate_input(640,512,2,benchmark_input_seed(seed),"mixed")
def parent(x,mode):
 with patched(mode):return sub.custom_kernel(x)
def elapsed(fn):
 clear_l2_cache();a,b=torch.cuda.Event(True),torch.cuda.Event(True);a.record();o=fn();b.record();b.synchronize();v=float(a.elapsed_time(b));del o;return v
def paired(x,mode,n=16):
 parent(x,"base");parent(x,mode);torch.cuda.synchronize();a=[];b=[];d=[]
 for i in range(n):
  local={}
  for v in (("base",mode) if not i&1 else (mode,"base")):local[v]=elapsed(lambda v=v:parent(x,v))
  a.append(local["base"]);b.append(local[mode]);d.append(local["base"]-local[mode])
 return {"base_median_ms":statistics.median(a),"candidate_median_ms":statistics.median(b),"paired_saving_median_ms":statistics.median(d),"wins":sum(x>0 for x in d),"pairs":n}
@torch.no_grad()
def main():
 digest=hashlib.sha256((ROOT/"submission.py").read_bytes()).hexdigest()
 if digest!=EXPECTED:raise RuntimeError(digest)
 x=matrix();rows={}
 for mode in ("tf32","tf32_newton_high","tf32_newton_highest"):
  check=list(check_implementation(x,parent(x,mode)))
  rows[mode]={"checker":check,"timing":paired(x,mode) if check[0] else None}
  print(json.dumps({mode:rows[mode]}),flush=True)
 passing=[(mode,row) for mode,row in rows.items() if row["checker"][0] and row["timing"]["paired_saving_median_ms"]>0]
 best=max(passing,key=lambda item:item[1]["timing"]["paired_saving_median_ms"])[0] if passing else None
 rotations=[]
 if best:
  for seed in (17,5907,99173,20260703,3,42,123,1729):
   y=matrix(seed);c=list(check_implementation(y,parent(y,best)));rotations.append({"rotation":seed,"checker":c})
   if not c[0]:break
 result={"experiment":"E1271 mixed512 TF32 replay plus optional Newton","submission_sha256":EXPECTED,"variants":rows,"best":best,"rotations":rotations,"submission_modified":False}
 result["decision"]="CONSIDER" if best and len(rotations)==8 and all(r["checker"][0] for r in rotations) else "NO_GO"
 OUTPUT.write_text(json.dumps(result,indent=2)+"\n");print(json.dumps(result,indent=2),flush=True)
if __name__=="__main__":main()
