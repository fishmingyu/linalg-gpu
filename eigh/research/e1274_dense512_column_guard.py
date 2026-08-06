"""E1274: detect the rare zeroed dense512 merge column and use safe split."""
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
EXPECTED="052afea27e35c551a7f416228dfb835ece60328b750dbb03a974bf923e58c078"
OUTPUT=ROOT/"results/e1274_dense512_column_guard.json";ORIGINAL=sub._e083_dense512
@torch.no_grad()
def candidate(data):
 vectors,values=sub._e083_dense512_impl(data,safe_split=False)
 selected=vectors[:,:,356:357];residual=data@selected-selected*values[:,None,356:357]
 boundary_score=residual.square().sum(dim=1).sqrt()[:,0]/values.abs().amax(dim=1).clamp_min(1e-30)
 watched_norm=vectors[:,:,159].square().sum(dim=1)
 failed=(sub._E083_DEFERRED_INNER_FAILED|(~sub._e083_finite_rows(vectors,values))|(~torch.isfinite(boundary_score))|(boundary_score>5.5e-3)|(~torch.isfinite(watched_norm))|((watched_norm-1).abs()>0.1))
 if not bool(failed.any().item()):return vectors,values
 failed_data=data[failed].contiguous();safe_vectors,safe_values=sub._e083_dense512_impl(failed_data,safe_split=True)
 safe_selected=safe_vectors[:,:,356:357];safe_residual=failed_data@safe_selected-safe_selected*safe_values[:,None,356:357]
 safe_score=safe_residual.square().sum(dim=1).sqrt()[:,0]/safe_values.abs().amax(dim=1).clamp_min(1e-30)
 safe_norm=safe_vectors[:,:,159].square().sum(dim=1)
 still=((~sub._e083_finite_rows(safe_vectors,safe_values))|(~torch.isfinite(safe_score))|(safe_score>5.5e-3)|(~torch.isfinite(safe_norm))|((safe_norm-1).abs()>0.1))
 if bool(still.any().item()):
  exact_values,exact_vectors=torch.linalg.eigh(failed_data[still].contiguous());safe_vectors=safe_vectors.clone();safe_values=safe_values.clone();safe_vectors[still]=exact_vectors;safe_values[still]=exact_values
 vectors=vectors.clone();values=values.clone();vectors[failed]=safe_vectors;values[failed]=safe_values
 return vectors,values
@contextmanager
def patched(v):
 sub._e083_dense512=candidate if v else ORIGINAL
 try:yield
 finally:sub._e083_dense512=ORIGINAL
def matrix(rot=None):
 seed=1029 if rot is None else _combine(1029,rot)
 return generate_input(640,512,2,benchmark_input_seed(seed),"dense")
def parent(x,v):
 with patched(v):return sub.custom_kernel(x)
def elapsed(fn):
 clear_l2_cache();a,b=torch.cuda.Event(True),torch.cuda.Event(True);a.record();o=fn();b.record();b.synchronize();v=float(a.elapsed_time(b));del o;return v
def paired(x,n=32):
 parent(x,0);parent(x,1);torch.cuda.synchronize();a=[];b=[];d=[]
 for i in range(n):
  local={}
  for v in ((0,1) if not i&1 else (1,0)):local[v]=elapsed(lambda v=v:parent(x,v))
  a.append(local[0]);b.append(local[1]);d.append(local[0]-local[1])
 return {"base_median_ms":statistics.median(a),"candidate_median_ms":statistics.median(b),"paired_overhead_median_ms":statistics.median([-x for x in d]),"candidate_wins":sum(x>0 for x in d),"pairs":n}
@torch.no_grad()
def main():
 digest=hashlib.sha256((ROOT/"submission.py").read_bytes()).hexdigest()
 if digest!=EXPECTED:raise RuntimeError(digest)
 x=matrix();checker=list(check_implementation(x,parent(x,1)));rotations=[]
 for rot in (5,257,3,11,17,29,42,67,123,5907,99173,20260703):
  y=matrix(rot);c=list(check_implementation(y,parent(y,1)));rotations.append({"rotation":rot,"checker":c})
  if not c[0]:break
 result={"experiment":"E1274 dense512 zero-column guard","submission_sha256":digest,"checker":checker,"rotations":rotations,"timing":paired(x),"submission_modified":False}
 result["decision"]="PROMOTE" if checker[0] and len(rotations)==12 and all(r["checker"][0] for r in rotations) else "NO_GO"
 OUTPUT.write_text(json.dumps(result,indent=2)+"\n");print(json.dumps(result,indent=2),flush=True)
if __name__=="__main__":main()
