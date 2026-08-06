"""E1284: apply E1282's split twisted-solve/MGS layout to n96 leaves."""

from contextlib import contextmanager
from functools import lru_cache
import ctypes,hashlib,json,statistics
from pathlib import Path
import torch
import submission as sub
from eval import _combine
from reference import check_implementation,generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache

ROOT=Path(__file__).resolve().parents[1]
EXPECTED="cdef91e44817432920ac89cfd801d98f2cab9fc1bd58a0a776ed8dacf69206e3"
OUTPUT=ROOT/"results/e1284_rankdef_n96_split_solve_mgs.json"
ORIGINAL=sub._e204_rankdef_n96_eigh
N=96

def digest():return hashlib.sha256((ROOT/"submission.py").read_bytes()).hexdigest()

def solve_source(min_blocks):
 name=f"e1284_n96_twisted18_mb{min_blocks}";source=sub._TRIDIAG_TWISTED512_SOURCE
 for old,new in (("constexpr int N = 512;","constexpr int N = 96;"),("__launch_bounds__(512, 1)",f"__launch_bounds__(96, {min_blocks})"),("tridiag_twisted512",name),("for (int step = 0; step < 30; ++step)","for (int step = 0; step < 18; ++step)")):
  if source.count(old)!=1:raise RuntimeError(old)
  source=source.replace(old,new,1)
 signature='''    const float* __restrict__ matrix,
    float* __restrict__ vectors,
    float* __restrict__ values,
    float* __restrict__ left_workspace) {'''
 replacement='''    const float* __restrict__ diagonal_input,
    const float* __restrict__ off_input,
    float* __restrict__ vectors,
    float* __restrict__ values,
    float* __restrict__ left_workspace) {'''
 source=source.replace(signature,replacement,1)
 header='''    const int batch = blockIdx.x;
    const int eigen = threadIdx.x;
    const long long mb = (long long)batch * N * N;
    __shared__ float diagonal[N];
    __shared__ float off[N];
    __shared__ float bounds[2];
    diagonal[eigen] = matrix[mb + (long long)eigen * N + eigen];
    off[eigen] = eigen + 1 < N
        ? matrix[mb + (long long)(eigen + 1) * N + eigen] : 0.0f;
    __syncthreads();'''
 new_header='''    const int batch = blockIdx.x;
    const int eigen = threadIdx.x;
    const long long mb = (long long)batch * N * N;
    __shared__ float diagonal[N];
    __shared__ float off[N];
    __shared__ float bounds[2];
    diagonal[eigen] = diagonal_input[(long long)batch * N + eigen];
    off[eigen] = off_input[(long long)batch * N + eigen];
    __syncthreads();'''
 if source.count(header)!=1:raise RuntimeError("input anchor")
 return name,source.replace(header,new_header,1)

@lru_cache(maxsize=None)
def solve_kernel(min_blocks):
 name,source=solve_source(min_blocks);return sub.CUDAKernel(sub._fast_nvrtc_compile(source,name),name)

MGS_NAME="e1284_n96_adjacent_two_color_mgs"
MGS_SOURCE=sub._E1282_N128_MGS_SOURCE.replace(sub._E1282_N128_MGS_NAME,MGS_NAME,1).replace("constexpr int N=128;","constexpr int N=96;",1)
@lru_cache(maxsize=1)
def mgs_kernel():return sub.CUDAKernel(sub._fast_nvrtc_compile(MGS_SOURCE,MGS_NAME),MGS_NAME)

def attrs(kernel):
 lib=sub._fast_ctypes_driver();lib.cuFuncGetAttribute.restype=ctypes.c_int;lib.cuFuncGetAttribute.argtypes=[ctypes.POINTER(ctypes.c_int),ctypes.c_int,ctypes.c_void_p];out={}
 for label,a in (("max_threads",0),("static_shared",1),("local_bytes",3),("registers",4)):
  value=ctypes.c_int();error=lib.cuFuncGetAttribute(ctypes.byref(value),a,kernel._func)
  if error:raise RuntimeError((label,error))
  out[label]=value.value
 return out

@torch.no_grad()
def candidate_leaf(data,min_blocks):
 batch=data.shape[0];saved=torch.empty_like(data);diagonal=torch.empty(data.shape[:-1],device=data.device);off=torch.empty_like(diagonal);vectors=torch.empty_like(data);values=torch.empty_like(diagonal);workspace=torch.empty_like(data);timers=torch.empty((batch,5),device=data.device,dtype=torch.int64)
 sub._e204_rankdef_n96_reduce_kernel().launch((batch,1,1),(192,1,1),(data,saved,diagonal,off,timers),shared_mem=sub._E204_RANKDEF_N96_REDUCE_SHARED)
 solve_kernel(min_blocks).launch((batch,1,1),(96,1,1),(diagonal,off,vectors,values,workspace))
 mgs_kernel().launch((batch,1,1),(256,1,1),(vectors,values,batch))
 return sub._tensor_wy_backtransform_saved_(vectors,saved),values

@contextmanager
def patched(min_blocks):
 if min_blocks is not None:sub._e204_rankdef_n96_eigh=lambda data:candidate_leaf(data,min_blocks)
 try:yield
 finally:sub._e204_rankdef_n96_eigh=ORIGINAL

def matrix(rotation=None):
 declared=770003 if rotation is None else _combine(770003,rotation)
 return generate_input(640,512,0,benchmark_input_seed(declared),"rankdef")
@torch.no_grad()
def parent(data,min_blocks):
 with patched(min_blocks):return sub.custom_kernel(data)
@torch.no_grad()
def capture(data):
 rows=[]
 def wrapper(value):
  if not rows:rows.append(value.detach().clone())
  return ORIGINAL(value)
 sub._e204_rankdef_n96_eigh=wrapper
 try:o=sub.custom_kernel(data);del o;torch.cuda.synchronize()
 finally:sub._e204_rankdef_n96_eigh=ORIGINAL
 if len(rows)!=1:raise RuntimeError(len(rows))
 return rows[0]
def elapsed(fn):
 clear_l2_cache();a,b=torch.cuda.Event(True),torch.cuda.Event(True);a.record();o=fn();b.record();b.synchronize();v=float(a.elapsed_time(b));del o;return v
def paired(a,b,pairs=24):
 a();b();torch.cuda.synchronize();x=[];y=[];d=[]
 for i in range(pairs):
  local={}
  for key,fn in (((0,a),(1,b)) if not i&1 else ((1,b),(0,a))):local[key]=elapsed(fn)
  x.append(local[0]);y.append(local[1]);d.append(local[0]-local[1])
 return {"base_median_ms":statistics.median(x),"candidate_median_ms":statistics.median(y),"paired_saving_median_ms":statistics.median(d),"wins":sum(v>0 for v in d),"pairs":pairs,"base_samples_ms":x,"candidate_samples_ms":y,"paired_savings_ms":d}

@torch.no_grad()
def main():
 if digest()!=EXPECTED:raise RuntimeError(digest())
 data=matrix();leaves=capture(data);base=ORIGINAL(leaves);variants={}
 for mb in (8,12,16):
  try:
   cand=candidate_leaf(leaves,mb);output=parent(data,mb)
   variants[str(mb)]={"attributes":attrs(solve_kernel(mb)),"mgs_attributes":attrs(mgs_kernel()),"vectors_max_abs":float((base[0]-cand[0]).abs().amax()),"values_max_abs":float((base[1]-cand[1]).abs().amax()),"parent_checker":list(check_implementation(data,output)),"leaf_timing":paired(lambda:ORIGINAL(leaves),lambda mb=mb:candidate_leaf(leaves,mb),24)}
  except Exception as error:
   torch.cuda.synchronize();variants[str(mb)]={"error":f"{type(error).__name__}: {error}"}
 eligible=[(row["leaf_timing"]["paired_saving_median_ms"],int(label)) for label,row in variants.items() if row.get("parent_checker",[False])[0] and row["leaf_timing"]["paired_saving_median_ms"]>=0.2]
 selected=max(eligible)[1] if eligible else None;parent_timing=None;rotations=[]
 if selected is not None:
  parent_timing=paired(lambda:parent(data,None),lambda:parent(data,selected),32)
  if parent_timing["paired_saving_median_ms"]>=0.15:
   for rotation in (17,5907,99173,20260703,3,5,11,42):
    rotated=matrix(rotation);check=list(check_implementation(rotated,parent(rotated,selected)));rotations.append({"rotation":rotation,"checker":check})
    if not check[0]:break
 result={"experiment":"E1284 rankdef n96 split solve/MGS","submission_sha256":digest(),"leaf_shape":list(leaves.shape),"variants":variants,"selected":selected,"parent_timing":parent_timing,"rotations":rotations,"kill_criterion":"leaf saving below 0.2 ms or parent saving below 0.15 ms","decision":"PROMOTE" if len(rotations)==8 and all(r["checker"][0] for r in rotations) else "NO_GO","submission_modified":False}
 OUTPUT.write_text(json.dumps(result,indent=2)+"\n");print(json.dumps(result,indent=2),flush=True)
if __name__=="__main__":main()
