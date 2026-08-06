"""E1261: delete the dead full-Q clone before n1024 sparse-WY replay."""

from contextlib import contextmanager
import hashlib, json, statistics
from pathlib import Path
import torch
import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache

ROOT=Path(__file__).resolve().parents[1]
EXPECTED="b25d856d8d24c443cc968fd1ad3929886fbd754b4033b9d400fdb8828f35eaf6"
OUTPUT=ROOT/"results/e1261_inplace_sparse_wy1024.json"
ORIGINAL=sub._e549_sparse_wy1024_replay

@torch.no_grad()
def candidate(vectors,reflectors):
    batch=vectors.shape[0]
    operators=torch.empty((batch,32,32,64,64),device=vectors.device,dtype=torch.float16)
    sub._e549_build_band32_sparse_wy1024[(batch,sub._E549_ACTIVE_SPARSE_WY_OPERATORS)](reflectors,operators,num_warps=2,num_stages=1)
    sub._e549_band32_sparse_wy1024_replay[(batch,16)](vectors,operators,block_cols=64,num_warps=4,num_stages=1)
    return vectors

@contextmanager
def patched(value):
    sub._e549_sparse_wy1024_replay=candidate if value else ORIGINAL
    try:yield
    finally:sub._e549_sparse_wy1024_replay=ORIGINAL

def elapsed(fn):
    clear_l2_cache();a,b=torch.cuda.Event(True),torch.cuda.Event(True);a.record();o=fn();b.record();b.synchronize();v=float(a.elapsed_time(b));del o;return v
def paired(a,b,pairs=32):
    a();b();torch.cuda.synchronize();x=[];y=[];d=[]
    for i in range(pairs):
        order=((0,a),(1,b)) if not i&1 else ((1,b),(0,a));local={}
        for k,f in order:local[k]=elapsed(f)
        x.append(local[0]);y.append(local[1]);d.append(local[0]-local[1])
    return {"base_median_ms":statistics.median(x),"candidate_median_ms":statistics.median(y),"paired_saving_median_ms":statistics.median(d),"wins":sum(v>0 for v in d),"pairs":pairs}

@torch.no_grad()
def main():
    digest=hashlib.sha256((ROOT/"submission.py").read_bytes()).hexdigest()
    if digest!=EXPECTED:raise RuntimeError(digest)
    data=generate_input(60,1024,2,benchmark_input_seed(770002),"mixed")
    def parent(value):
        with patched(value):return sub.custom_kernel(data)
    ref=parent(False);out=parent(True)
    result={"experiment":"E1261 in-place sparse WY1024","submission_sha256":EXPECTED,
            "q_bitwise":bool(torch.equal(ref[0],out[0])),"l_bitwise":bool(torch.equal(ref[1],out[1])),
            "checker":list(check_implementation(data,out)),"parent_timing":paired(lambda:parent(False),lambda:parent(True)),"submission_modified":False}
    result["decision"]="PROMOTE" if result["q_bitwise"] and result["l_bitwise"] and result["parent_timing"]["paired_saving_median_ms"]>0 else "NO_GO"
    OUTPUT.write_text(json.dumps(result,indent=2)+"\n");print(json.dumps(result,indent=2),flush=True)
if __name__=="__main__":main()
