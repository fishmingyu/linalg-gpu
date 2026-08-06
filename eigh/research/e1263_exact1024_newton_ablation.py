"""E1263: test whether exact1024 sparse-WY output needs both Newton steps."""

from contextlib import contextmanager
import hashlib,inspect,json,statistics
from pathlib import Path
import torch
import submission as sub
from eval import _combine
from reference import check_implementation,generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache

ROOT=Path(__file__).resolve().parents[1]
EXPECTED="42aae324a1392099c99cff1bc4ca6e4a3f07b53a574f59714b92e734f059a573"
OUTPUT=ROOT/"results/e1263_exact1024_newton_ablation.json"
ORIGINAL=sub._e549_owned_exact1024
source=inspect.getsource(ORIGINAL)
if source.count("for _ in range (2 ):")!=1:raise RuntimeError("loop changed")
source=source.replace("def _e549_owned_exact1024 (","def e1263_one_newton (",1).replace("for _ in range (2 ):","for _ in range (1 ):",1)
exec(source,sub.__dict__)
CANDIDATE=sub.e1263_one_newton

@contextmanager
def patched(v):
 sub._e549_owned_exact1024=CANDIDATE if v else ORIGINAL
 try:yield
 finally:sub._e549_owned_exact1024=ORIGINAL
def matrix(rot=None):
 seed=770002 if rot is None else _combine(770002,rot)
 return generate_input(60,1024,2,benchmark_input_seed(seed),"mixed")
@torch.no_grad()
def parent(x,v):
 with patched(v):return sub.custom_kernel(x)
def elapsed(fn):
 clear_l2_cache();a,b=torch.cuda.Event(True),torch.cuda.Event(True);a.record();o=fn();b.record();b.synchronize();v=float(a.elapsed_time(b));del o;return v
def paired(x,n=24):
 parent(x,0);parent(x,1);torch.cuda.synchronize();d=[];a=[];b=[]
 for i in range(n):
  order=(0,1) if not i&1 else (1,0);local={}
  for v in order:local[v]=elapsed(lambda v=v:parent(x,v))
  a.append(local[0]);b.append(local[1]);d.append(local[0]-local[1])
 return {"base_median_ms":statistics.median(a),"candidate_median_ms":statistics.median(b),"paired_saving_median_ms":statistics.median(d),"wins":sum(x>0 for x in d),"pairs":n}
@torch.no_grad()
def main():
 digest=hashlib.sha256((ROOT/"submission.py").read_bytes()).hexdigest()
 if digest!=EXPECTED:raise RuntimeError(digest)
 x=matrix();out=parent(x,1);check=list(check_implementation(x,out));rot=[]
 if check[0]:
  for seed in (17,5907,99173,20260703,3,42,123,1729):
   y=matrix(seed);c=list(check_implementation(y,parent(y,1)));rot.append({"rotation":seed,"checker":c})
   if not c[0]:break
 result={"experiment":"E1263 exact1024 one Newton","submission_sha256":EXPECTED,"checker":check,
         "rotations":rot,"timing":paired(x) if check[0] else None,"submission_modified":False}
 result["decision"]="PROMOTE" if check[0] and len(rot)==8 and all(r["checker"][0] for r in rot) and result["timing"]["paired_saving_median_ms"]>0 else "NO_GO"
 OUTPUT.write_text(json.dumps(result,indent=2)+"\n");print(json.dumps(result,indent=2),flush=True)
if __name__=="__main__":main()
