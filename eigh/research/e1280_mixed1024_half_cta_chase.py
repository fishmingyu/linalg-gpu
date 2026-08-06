"""E1280: two-resident 512-thread mapping for the n1024 B32 main chase."""
from contextlib import contextmanager
from functools import lru_cache
import hashlib,json,statistics
from pathlib import Path
import torch
import submission as sub
from eval import _combine
from reference import check_implementation,generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache

ROOT=Path(__file__).resolve().parents[1]
EXPECTED="83e7872e28fd352a63c07a9ab69e2e240c0bd2706a4d773f4778ff3319a3d889"
OUTPUT=ROOT/"results/e1280_mixed1024_half_cta_chase.json";ORIGINAL=sub._e549_band32_to_tridiagonal_n1024;CAPTURE=None
@lru_cache(maxsize=1)
def kernel():
 name="e1280_b32_lower_main_t512";src=sub._e1208_b32_main_source().replace(sub._E1208_B32_MAIN_NAME,name,1)
 old='''const int subgroup =
                quad ? (warp >> 3) : (pair ? (warp >> 4) : 0);
            const int local_warp =
                quad ? (warp & 7) : (pair ? (warp & 15) : warp);
            const int local_warps = quad ? 8 : (pair ? 16 : warps);'''
 new='''const int subgroup =
                quad ? (warp >> 2) : (pair ? (warp >> 3) : 0);
            const int local_warp =
                quad ? (warp & 3) : (pair ? (warp & 7) : warp);
            const int local_warps = quad ? 4 : (pair ? 8 : warps);'''
 if src.count(old)!=1:raise RuntimeError("ownership anchor changed")
 src=src.replace(old,new,1)
 tile="const int tile_copies = quad ? 4 : (pair ? 2 : 1);"
 if src.count(tile)!=1:raise RuntimeError("tile-copy anchor changed")
 src=src.replace(tile,"const int tile_copies = quad ? 8 : (pair ? 4 : 2);",1)
 return sub.CUDAKernel(sub._fast_nvrtc_compile(src,name),name)
@torch.no_grad()
def chase(matrix,candidate):
 b=matrix.shape[0];out=matrix.clone();refl=torch.empty((b,1024,32,64),device=matrix.device)
 (kernel() if candidate else sub._e1208_b32_main_kernel()).launch((b*4,1,1),((512 if candidate else 1024),1,1),(out,refl))
 tiles=(1024-sub._E1208_B32_BOUNDARY+31)//32
 sub._e1208_b32_mirror_kernel().launch((b,tiles,tiles),(32,8,1),(out,b))
 sub._e1208_b32_tail_kernel().launch((b*4,1,1),(1024,1,1),(out,refl))
 return out,refl
def wrapper(matrix):
 global CAPTURE
 if CAPTURE=="request":CAPTURE=matrix.clone()
 return chase(matrix,True)
@contextmanager
def patched(candidate,capture=False):
 global CAPTURE;CAPTURE="request" if capture else None;sub._e549_band32_to_tridiagonal_n1024=wrapper if candidate else ORIGINAL
 try:yield
 finally:sub._e549_band32_to_tridiagonal_n1024=ORIGINAL
def matrix(rot=None):
 seed=770002 if rot is None else _combine(770002,rot)
 return generate_input(60,1024,2,benchmark_input_seed(seed),"mixed")
def parent(x,candidate,capture=False):
 with patched(candidate,capture):return sub.custom_kernel(x)
def elapsed(fn):
 clear_l2_cache();a,b=torch.cuda.Event(True),torch.cuda.Event(True);a.record();o=fn();b.record();b.synchronize();v=float(a.elapsed_time(b));del o;return v
def paired(a,b,pairs=24):
 a();b();torch.cuda.synchronize();x=[];y=[];d=[]
 for i in range(pairs):
  local={}
  for k,f in ((0,a),(1,b)) if not i&1 else ((1,b),(0,a)):local[k]=elapsed(f)
  x.append(local[0]);y.append(local[1]);d.append(local[0]-local[1])
 return {"base_median_ms":statistics.median(x),"candidate_median_ms":statistics.median(y),"paired_saving_median_ms":statistics.median(d),"wins":sum(v>0 for v in d),"pairs":pairs}
@torch.no_grad()
def main():
 digest=hashlib.sha256((ROOT/"submission.py").read_bytes()).hexdigest()
 if digest!=EXPECTED:raise RuntimeError(digest)
 x=matrix();parent(x,False);parent(x,True,capture=True);exact=CAPTURE
 base=chase(exact,False);cand=chase(exact,True);torch.cuda.synchronize()
 numerical={"matrix_bitwise":bool(torch.equal(base[0],cand[0])),"reflectors_bitwise":bool(torch.equal(base[1],cand[1])),"matrix_max_abs":float((base[0]-cand[0]).abs().amax()),"reflectors_max_abs":float((base[1]-cand[1]).abs().amax())}
 stage=paired(lambda:chase(exact,False),lambda:chase(exact,True),32)
 checker=list(check_implementation(x,parent(x,True))) if numerical["matrix_bitwise"] and numerical["reflectors_bitwise"] else [False,"stage mismatch"]
 parent_timing=paired(lambda:parent(x,False),lambda:parent(x,True),32) if checker[0] and stage["paired_saving_median_ms"]>0 else None
 rotations=[]
 if parent_timing and parent_timing["paired_saving_median_ms"]>0.2:
  for rot in (17,5907,99173,20260703,3,5,11,42):
   y=matrix(rot);c=list(check_implementation(y,parent(y,True)));rotations.append({"rotation":rot,"checker":c})
   if not c[0]:break
 result={"experiment":"E1280 mixed1024 half-CTA B32 main","submission_sha256":digest,"exact_shape":list(exact.shape),"numerical":numerical,"stage_timing":stage,"checker":checker,"parent_timing":parent_timing,"rotations":rotations,"submission_modified":False}
 result["decision"]="PROMOTE" if len(rotations)==8 and all(r["checker"][0] for r in rotations) else "NO_GO"
 OUTPUT.write_text(json.dumps(result,indent=2)+"\n");print(json.dumps(result,indent=2),flush=True)
if __name__=="__main__":main()
