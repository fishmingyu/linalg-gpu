"""E842: use the existing complete-QR child finish for pure dense1024."""
from __future__ import annotations
import contextlib,hashlib,json,statistics
from pathlib import Path
import torch
import submission as sub
from eval import _combine
from reference import check_implementation,generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache
ROOT=Path(__file__).resolve().parents[1];EXPECTED_HASH="c7986aee614ea1a89837cf3285795688e00937ab3c0936290ed8aed9ea7099ef";OUTPUT=ROOT/"results/e842_dense1024_child_complete_qr.json";ORIGINAL=sub._dense_1024_specialized
def sh():return hashlib.sha256((ROOT/"submission.py").read_bytes()).hexdigest()
def matrix_for(r=None):
 d=75342 if r is None else _combine(75342,r);return generate_input(60,1024,2,benchmark_input_seed(d),"dense")
def candidate(x,**kw):kw["child_complete_qr"]=True;return ORIGINAL(x,**kw)
@contextlib.contextmanager
def patched(c):
 sub._dense_1024_specialized=candidate if c else ORIGINAL
 try:yield
 finally:sub._dense_1024_specialized=ORIGINAL
@torch.no_grad()
def parent(x,c):
 with patched(c):return sub.custom_kernel(x)
def elapsed(f):
 clear_l2_cache();a,b=torch.cuda.Event(True),torch.cuda.Event(True);a.record();o=f();b.record();b.synchronize();v=float(a.elapsed_time(b));del o;return v
def paired(a,b,p=16):
 for _ in range(12):a();b()
 ss=[];aa=[];bb=[]
 for i in range(p):
  v=[elapsed(a),elapsed(b),elapsed(b),elapsed(a)];x=.5*(v[0]+v[3]);y=.5*(v[1]+v[2]);aa.append(x);bb.append(y);ss.append(x-y);print(i,v,ss[-1],flush=True)
 return {"old_median_ms":statistics.median(aa),"new_median_ms":statistics.median(bb),"paired_saving_median_ms":statistics.median(ss),"new_wins":sum(x>0 for x in ss),"paired_savings_ms":ss}
@torch.no_grad()
def main():
 if sh()!=EXPECTED_HASH:raise RuntimeError(sh())
 x=matrix_for();checker=list(check_implementation(x,parent(x,True)));timing=paired(lambda:parent(x,False),lambda:parent(x,True)) if checker[0] else None;rots=[]
 if timing and timing["paired_saving_median_ms"]>=.3:
  for r in (17,5907,99173,20260703,271828,314159):
   y=matrix_for(r);c=list(check_implementation(y,parent(y,True)));rots.append({"rotation":r,"checker":c});print(rots[-1],flush=True)
   if not c[0]:break
 result={"experiment":"E842 dense1024 child complete QR","submission_sha256":EXPECTED_HASH,"checker":checker,"parent":timing,"rotations":rots,"submission_sha256_at_finish":sh(),"submission_modified":False};OUTPUT.write_text(json.dumps(result,indent=2)+"\n");print(json.dumps(result,indent=2),flush=True)
if __name__=="__main__":main()
