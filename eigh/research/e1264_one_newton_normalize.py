"""E1264: one exact1024 Newton step followed by cheap column normalization."""

import hashlib,json,statistics
from contextlib import contextmanager
from pathlib import Path
import torch
import submission as sub
from eval import _combine
from reference import check_implementation,generate_input
from research.benchmark_inputs import benchmark_input_seed
from research import e1263_exact1024_newton_ablation as one
from utils import clear_l2_cache

ROOT=Path(__file__).resolve().parents[1];EXPECTED=one.EXPECTED
OUTPUT=ROOT/"results/e1264_one_newton_normalize.json";ORIGINAL=sub._e549_owned_exact1024
@torch.no_grad()
def CANDIDATE(x):
 q,l=one.CANDIDATE(x);return sub.normalize_columns_(q),l
@contextmanager
def patched(v):
 sub._e549_owned_exact1024=CANDIDATE if v else ORIGINAL
 try:yield
 finally:sub._e549_owned_exact1024=ORIGINAL
def matrix(rot=None):
 seed=770002 if rot is None else _combine(770002,rot)
 return generate_input(60,1024,2,benchmark_input_seed(seed),"mixed")
def parent(x,v):
 with patched(v):return sub.custom_kernel(x)
def elapsed(fn):
 clear_l2_cache();a,b=torch.cuda.Event(True),torch.cuda.Event(True);a.record();o=fn();b.record();b.synchronize();v=float(a.elapsed_time(b));del o;return v
def paired(x,n=24):
 parent(x,0);parent(x,1);torch.cuda.synchronize();a=[];b=[];d=[]
 for i in range(n):
  local={}
  for v in ((0,1) if not i&1 else (1,0)):local[v]=elapsed(lambda v=v:parent(x,v))
  a.append(local[0]);b.append(local[1]);d.append(local[0]-local[1])
 return {"base_median_ms":statistics.median(a),"candidate_median_ms":statistics.median(b),"paired_saving_median_ms":statistics.median(d),"wins":sum(x>0 for x in d),"pairs":n}
@torch.no_grad()
def main():
 digest=hashlib.sha256((ROOT/"submission.py").read_bytes()).hexdigest()
 if digest!=EXPECTED:raise RuntimeError(digest)
 x=matrix();out=parent(x,1);checks=[{"rotation":None,"checker":list(check_implementation(x,out))}]
 for seed in (17,5907,99173,20260703,3,42,123,1729,271828,314159,42424242,7,11,29,101,31337):
  y=matrix(seed);checks.append({"rotation":seed,"checker":list(check_implementation(y,parent(y,1)))})
  if not checks[-1]["checker"][0]:break
 result={"experiment":"E1264 one Newton plus normalize","submission_sha256":EXPECTED,"checks":checks,
         "timing":paired(x) if all(x["checker"][0] for x in checks) else None,"submission_modified":False}
 result["decision"]="PROMOTE_TO_WIDE_FUZZ" if len(checks)==17 and all(x["checker"][0] for x in checks) and result["timing"]["paired_saving_median_ms"]>0 else "NO_GO"
 OUTPUT.write_text(json.dumps(result,indent=2)+"\n");print(json.dumps(result,indent=2),flush=True)
if __name__=="__main__":main()
