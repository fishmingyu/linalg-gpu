"""E1266: tensor-core dense-panel replay followed by two Newton corrections."""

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
EXPECTED="42aae324a1392099c99cff1bc4ca6e4a3f07b53a574f59714b92e734f059a573"
OUTPUT=ROOT/"results/e1266_tf32_replay_then_newton.json";ORIGINAL=sub._e549_owned_exact1024

@torch.no_grad()
def replay(q,panels,use_tf32):
 n=q.shape[-1];block_cols=32
 for active_start,panel,triangular in reversed(panels):
  panel_rows=n-active_start
  sub._compact_wy_backtransform_kernel[(q.shape[0],triton.cdiv(n,block_cols))](
   q,panel,triangular,n,active_start,panel_rows,panel.stride(0),0,panel.stride(2),32,0,
   triangular.stride(0),0,panel_width=32,masked_support=False,projection_stages=2,
   block_rows=32,block_cols=block_cols,use_tf32=use_tf32,num_warps=4,num_stages=2)
 return q

@torch.no_grad()
def candidate(matrix,mode):
 native=sub._e549_native_band32_mask(matrix);dense_mask=~native
 if not bool(native.any()):
  band,panels=sub.dense_to_band32(matrix,precision="tf32",save_panels=True,symmetric_update=True,cluster_gram=True);dense_count=matrix.shape[0]
 else:
  dense_input=matrix[dense_mask].contiguous();band_input=matrix[native].contiguous()
  if dense_input.shape[0]:reduced,panels=sub.dense_to_band32(dense_input,precision="tf32",save_panels=True,symmetric_update=True,cluster_gram=True)
  else:reduced,panels=dense_input,[]
  band=torch.cat((reduced,band_input),0);dense_count=dense_input.shape[0]
 tridiagonal,reflectors=sub._e549_band32_to_tridiagonal_n1024(band)
 vectors,values=sub._e549_tridiag_solve1024(tridiagonal)
 previous=torch.get_float32_matmul_precision();torch.set_float32_matmul_precision("high")
 vectors=sub._e549_sparse_wy1024_replay(vectors,reflectors)
 if dense_count:
  if mode=="tf32":replay(vectors[:dense_count],panels,True)
  else:sub.dense_panel_backtransform(vectors[:dense_count],panels,precision="highest")
 for _ in range(2):
  gram=vectors.mT@vectors;gram.mul_(-0.5);gram.diagonal(dim1=-2,dim2=-1).add_(1.5);vectors=vectors@gram
 torch.set_float32_matmul_precision(previous);dense_vectors=vectors[:dense_count]
 if not bool(native.any()):return dense_vectors,values
 oq=torch.empty_like(matrix);ol=torch.empty(matrix.shape[:-1],device=matrix.device)
 oq[dense_mask]=dense_vectors;ol[dense_mask]=values[:dense_count];oq[native]=vectors[dense_count:];ol[native]=values[dense_count:]
 return oq,ol

@contextmanager
def patched(mode):
 sub._e549_owned_exact1024=ORIGINAL if mode=="base" else lambda x:candidate(x,mode)
 try:yield
 finally:sub._e549_owned_exact1024=ORIGINAL
def matrix(rot=None):
 seed=770002 if rot is None else _combine(770002,rot)
 return generate_input(60,1024,2,benchmark_input_seed(seed),"mixed")
def parent(x,mode):
 with patched(mode):return sub.custom_kernel(x)
def elapsed(fn):
 clear_l2_cache();a,b=torch.cuda.Event(True),torch.cuda.Event(True);a.record();o=fn();b.record();b.synchronize();v=float(a.elapsed_time(b));del o;return v
def paired(x,mode,n=24):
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
 for mode in ("ieee","tf32"):
  out=parent(x,mode);check=list(check_implementation(x,out));rows[mode]={"checker":check}
  if check[0]:rows[mode]["timing"]=paired(x,mode)
 rotations=[]
 if rows["tf32"]["checker"][0]:
  for seed in (17,5907,99173,20260703,3,42,123,1729):
   y=matrix(seed);c=list(check_implementation(y,parent(y,"tf32")));rotations.append({"rotation":seed,"checker":c})
   if not c[0]:break
 result={"experiment":"E1266 TF32 dense replay then Newton","submission_sha256":EXPECTED,"variants":rows,"rotations":rotations,"submission_modified":False}
 result["decision"]="PROMOTE_TO_WIDE_FUZZ" if len(rotations)==8 and all(x["checker"][0] for x in rotations) and rows["tf32"]["timing"]["paired_saving_median_ms"]>0 else "NO_GO"
 OUTPUT.write_text(json.dumps(result,indent=2)+"\n");print(json.dumps(result,indent=2),flush=True)
if __name__=="__main__":main()
