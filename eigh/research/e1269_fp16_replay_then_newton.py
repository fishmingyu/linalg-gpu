"""E1269: FP16-input/FP32-accumulate dense replay before two Newton steps."""
from contextlib import contextmanager
import hashlib,json,statistics
from pathlib import Path
import torch,triton
import triton.language as tl
import submission as sub
from eval import _combine
from reference import check_implementation,generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache

ROOT=Path(__file__).resolve().parents[1];EXPECTED="4b2395ed56c53c3ea06995ca958a4b1a8656fe34fa8e44917f9e8e7e82808ff4"
OUTPUT=ROOT/"results/e1269_fp16_replay_then_newton.json";ORIGINAL=sub.dense_panel_backtransform

@triton.jit
def fp16_replay_kernel(q,panel,triangular,n:tl.constexpr,active_start,panel_rows,
 panel_batch_stride,panel_column_stride,triangular_batch_stride,
 BLOCK_ROWS:tl.constexpr,BLOCK_COLS:tl.constexpr):
 batch=tl.program_id(0);cols=tl.program_id(1)*BLOCK_COLS+tl.arange(0,BLOCK_COLS);cm=cols<n;rank=tl.arange(0,32)
 projection=tl.zeros((32,BLOCK_COLS),tl.float32)
 for current in tl.range(0,panel_rows,BLOCK_ROWS,num_stages=2):
  local=current+tl.arange(0,BLOCK_ROWS);rows=active_start+local
  vt=tl.load(panel+batch*panel_batch_stride+local[None,:]+rank[:,None]*panel_column_stride,mask=local[None,:]<panel_rows,other=0.0).to(tl.float16)
  tile=tl.load(q+batch*n*n+rows[:,None]*n+cols[None,:],mask=(local[:,None]<panel_rows)&cm[None,:],other=0.0).to(tl.float16)
  projection+=tl.dot(vt,tile,out_dtype=tl.float32)
 t=tl.load(triangular+batch*triangular_batch_stride+rank[None,:]*32+rank[:,None]).to(tl.float16)
 transformed=tl.dot(t,projection.to(tl.float16),out_dtype=tl.float32)
 for current in tl.range(0,panel_rows,BLOCK_ROWS):
  local=current+tl.arange(0,BLOCK_ROWS);rows=active_start+local
  v=tl.load(panel+batch*panel_batch_stride+local[:,None]+rank[None,:]*panel_column_stride,mask=local[:,None]<panel_rows,other=0.0).to(tl.float16)
  address=q+batch*n*n+rows[:,None]*n+cols[None,:]
  tile=tl.load(address,mask=(local[:,None]<panel_rows)&cm[None,:],other=0.0)
  tile-=tl.dot(v,transformed.to(tl.float16),out_dtype=tl.float32)
  tl.store(address,tile,mask=(local[:,None]<panel_rows)&cm[None,:])

@torch.no_grad()
def fp16_replay(q,panels):
 n=q.shape[-1]
 for active,panel,t in reversed(panels):
  rows=n-active
  fp16_replay_kernel[(q.shape[0],triton.cdiv(n,32))](q,panel,t,n,active,rows,panel.stride(0),panel.stride(2),t.stride(0),BLOCK_ROWS=32,BLOCK_COLS=32,num_warps=4,num_stages=2)
 return q

def wrapper(q,panels,*,precision="high"):
 return fp16_replay(q,panels) if precision=="tf32" else ORIGINAL(q,panels,precision=precision)
@contextmanager
def patched(v):
 sub.dense_panel_backtransform=wrapper if v else ORIGINAL
 try:yield
 finally:sub.dense_panel_backtransform=ORIGINAL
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
 x=matrix();out=parent(x,1);check=list(check_implementation(x,out));rots=[]
 if check[0]:
  for seed in (17,5907,99173,20260703,3,42,123,1729):
   y=matrix(seed);c=list(check_implementation(y,parent(y,1)));rots.append({"rotation":seed,"checker":c})
   if not c[0]:break
 result={"experiment":"E1269 FP16 replay then Newton","submission_sha256":EXPECTED,"checker":check,"rotations":rots,"timing":paired(x) if check[0] else None,"submission_modified":False}
 result["decision"]="PROMOTE_TO_WIDE_FUZZ" if len(rots)==8 and all(x["checker"][0] for x in rots) and result["timing"]["paired_saving_median_ms"]>0 else "NO_GO"
 OUTPUT.write_text(json.dumps(result,indent=2)+"\n");print(json.dumps(result,indent=2),flush=True)
if __name__=="__main__":main()
