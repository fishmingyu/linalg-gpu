"""E1286: replace the 211-KiB cluster2 n320 solve by a global-workspace solve."""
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
EXPECTED="8f6e97573c32e6802c9fb909a71d20ee456ea63b14f600c5a24b4db9fe61429f"
OUTPUT=ROOT/"results/e1286_mixed512_n320_split_solve_mgs.json"
ORIGINAL=sub._e146_direct_eigh320
N=320
def digest():return hashlib.sha256((ROOT/"submission.py").read_bytes()).hexdigest()

def solve_source(min_blocks):
 name=f"e1286_n320_twisted23_mb{min_blocks}";source=sub._TRIDIAG_TWISTED512_SOURCE
 for old,new in (("constexpr int N = 512;","constexpr int N = 320;"),("__launch_bounds__(512, 1)",f"__launch_bounds__(320, {min_blocks})"),("tridiag_twisted512",name),("for (int step = 0; step < 30; ++step)","for (int step = 0; step < 23; ++step)")):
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
    float* __restrict__ left_workspace,
    const unsigned long long* __restrict__ timers) {'''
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
    if (eigen == 0) {
      volatile const unsigned long long* ready = timers + batch * 5 + 4;
      while (*ready == 0ULL) __nanosleep(64);
    }
    __syncthreads();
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

MGS_NAME="e1286_n320_half_adjacent_two_color_mgs"
MGS_SOURCE=r'''
#include <cuda_runtime.h>
extern "C" __global__ __launch_bounds__(256,4)
void e1286_n320_half_adjacent_two_color_mgs(
 float*__restrict__ q,const float*__restrict__ values,int batch){
 constexpr int N=320,HALF=160;int matrix=blockIdx.x>>1,half=blockIdx.x&1;
 if(matrix>=batch)return;int tid=threadIdx.x,warp=tid>>5,lane=tid&31;
 int first=half*HALF;float*local_q=q+(long long)matrix*N*N;
 const float*local_l=values+(long long)matrix*N;
 #pragma unroll
 for(int parity=0;parity<2;++parity){
  for(int local=1+parity+2*warp;local<HALF;local+=16){
   int column=first+local;float gap=local_l[column]-local_l[column-1];
   if(gap<5.0e-3f){float dot=0.f;
    for(int row=lane;row<N;row+=32)
     dot=fmaf(local_q[row*N+column-1],local_q[row*N+column],dot);
    #pragma unroll
    for(int offset=16;offset>0;offset>>=1)
     dot+=__shfl_down_sync(0xffffffffu,dot,offset);
    dot=__shfl_sync(0xffffffffu,dot,0);
    float inverse=rsqrtf(fmaxf(1.f-dot*dot,1.0e-12f));
    for(int row=lane;row<N;row+=32)
     local_q[row*N+column]=(local_q[row*N+column]
      -dot*local_q[row*N+column-1])*inverse;
   }
  }
  __syncthreads();
 }
}
'''
@lru_cache(maxsize=1)
def mgs_kernel():return sub.CUDAKernel(sub._fast_nvrtc_compile(MGS_SOURCE,MGS_NAME),MGS_NAME)
def attrs(k):
 lib=sub._fast_ctypes_driver();lib.cuFuncGetAttribute.restype=ctypes.c_int;lib.cuFuncGetAttribute.argtypes=[ctypes.POINTER(ctypes.c_int),ctypes.c_int,ctypes.c_void_p];out={}
 for label,a in (("max_threads",0),("static_shared",1),("local_bytes",3),("registers",4)):
  v=ctypes.c_int();error=lib.cuFuncGetAttribute(ctypes.byref(v),a,k._func)
  if error:raise RuntimeError((label,error))
  out[label]=v.value
 return out

@torch.no_grad()
def candidate_leaf(matrix,min_blocks):
 batch=matrix.shape[0];vectors=torch.empty_like(matrix);values=torch.empty((batch,N),device=matrix.device);saved=torch.empty_like(matrix);diagonal=torch.empty_like(values);off=torch.empty_like(values);workspace=torch.empty_like(matrix);timers=torch.zeros((batch,5),device=matrix.device,dtype=torch.int64)
 sub._e147_reduce320_kernel().launch((batch,1,1),(1024,1,1),(matrix,saved,diagonal,off,timers),shared_mem=sub._E147_REDUCE320_SHARED_BYTES)
 solve_kernel(min_blocks).launch_pdl((batch,1,1),(320,1,1),(diagonal,off,vectors,values,workspace,timers))
 mgs_kernel().launch((batch*2,1,1),(256,1,1),(vectors,values,batch))
 return sub._tensor_wy_backtransform_saved_(vectors,saved),values
@contextmanager
def patched(min_blocks):
 if min_blocks is not None:sub._e146_direct_eigh320=lambda matrix:candidate_leaf(matrix,min_blocks)
 try:yield
 finally:sub._e146_direct_eigh320=ORIGINAL
def matrix(rotation=None):
 declared=770001 if rotation is None else _combine(770001,rotation)
 return generate_input(640,512,2,benchmark_input_seed(declared),"mixed")
@torch.no_grad()
def parent(data,min_blocks):
 with patched(min_blocks):return sub.custom_kernel(data)
@torch.no_grad()
def capture(data):
 rows=[]
 def wrapper(value):
  if not rows:rows.append(value.detach().clone())
  return ORIGINAL(value)
 sub._e146_direct_eigh320=wrapper
 try:o=sub.custom_kernel(data);del o;torch.cuda.synchronize()
 finally:sub._e146_direct_eigh320=ORIGINAL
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
 for mb in (2,4,6):
  try:
   cand=candidate_leaf(leaves,mb);output=parent(data,mb)
   variants[str(mb)]={"attributes":attrs(solve_kernel(mb)),"mgs_attributes":attrs(mgs_kernel()),"vectors_max_abs":float((base[0]-cand[0]).abs().amax()),"values_max_abs":float((base[1]-cand[1]).abs().amax()),"parent_checker":list(check_implementation(data,output)),"leaf_timing":paired(lambda:ORIGINAL(leaves),lambda mb=mb:candidate_leaf(leaves,mb),20)}
  except Exception as error:
   torch.cuda.synchronize();variants[str(mb)]={"error":f"{type(error).__name__}: {error}"}
 eligible=[(row["leaf_timing"]["paired_saving_median_ms"],int(label)) for label,row in variants.items() if row.get("parent_checker",[False])[0] and row["leaf_timing"]["paired_saving_median_ms"]>=0.35]
 selected=max(eligible)[1] if eligible else None;parent_timing=None;rotations=[]
 if selected is not None:
  parent_timing=paired(lambda:parent(data,None),lambda:parent(data,selected),32)
  if parent_timing["paired_saving_median_ms"]>=0.25:
   for rotation in (17,5907,99173,20260703,3,5,11,42):
    rotated=matrix(rotation);check=list(check_implementation(rotated,parent(rotated,selected)));rotations.append({"rotation":rotation,"checker":check})
    if not check[0]:break
 result={"experiment":"E1286 mixed512 n320 split solve/MGS","submission_sha256":digest(),"leaf_shape":list(leaves.shape),"variants":variants,"selected":selected,"parent_timing":parent_timing,"rotations":rotations,"kill_criterion":"leaf saving below 0.35 ms or parent saving below 0.25 ms","decision":"PROMOTE" if len(rotations)==8 and all(r["checker"][0] for r in rotations) else "NO_GO","submission_modified":False}
 OUTPUT.write_text(json.dumps(result,indent=2)+"\n");print(json.dumps(result,indent=2),flush=True)
if __name__=="__main__":main()
