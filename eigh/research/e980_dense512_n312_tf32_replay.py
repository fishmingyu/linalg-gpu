"""E980: enable route-local TF32 compact-WY replay for E979 n312."""

from __future__ import annotations

import hashlib,json,statistics
from pathlib import Path
import torch,triton
import submission as sub
from reference import check_implementation,generate_input
from research.benchmark_inputs import benchmark_input_seed
from research import e979_dense512_owned_n312 as base
from utils import clear_l2_cache

ROOT=Path(__file__).resolve().parents[1];EXPECTED_HASH=base.EXPECTED_HASH
OUTPUT=ROOT/"results/e980_dense512_n312_tf32_replay_bad6f6e3.json"

def source_hash():return hashlib.sha256((ROOT/"submission.py").read_bytes()).hexdigest()

@torch.no_grad()
def replay(vectors,saved):
    batch,n,_=vectors.shape;pw=32;pt=(n-2+pw-1)//pw
    triangular=torch.empty((batch,pt,pw,pw),device=vectors.device,dtype=vectors.dtype)
    sub._householder_compact_t16_kernel[(batch,pt)](saved,triangular,n,pt,panel_width=pw,block_rows=32,num_warps=4,num_stages=2)
    for panel_id in range(pt-1,-1,-1):
        start=panel_id*pw;count=min(pw,n-2-start);active=start+1;rows=n-active
        sub._compact_wy_backtransform_kernel[(batch,triton.cdiv(n,64))](vectors,saved,triangular,n,active,rows,n*n,start*n+active,n,count,0,pt*pw*pw,panel_id*pw*pw,panel_width=pw,masked_support=True,projection_stages=1,block_rows=32,block_cols=64,use_tf32=True,num_warps=4,num_stages=1)
    return vectors

@torch.no_grad()
def owned(matrix):
    batch=matrix.shape[0];vectors=torch.empty_like(matrix);values=torch.empty((batch,base.N),device=matrix.device);saved=torch.empty_like(matrix);diag=torch.empty_like(values);off=torch.empty_like(values);timers=torch.empty((batch,5),device=matrix.device,dtype=torch.int64)
    base.reduce_kernel().launch((batch,1,1),(1024,1,1),(matrix,saved,diag,off,timers),shared_mem=base.REDUCE_SHARED)
    base.solve_kernel().launch((batch*2,1,1),(512,1,1),(saved,diag,off,vectors,values,timers),shared_mem=base.SOLVE_SHARED)
    return replay(vectors,saved),values

def elapsed(fn):
    clear_l2_cache();b=torch.cuda.Event(True);e=torch.cuda.Event(True);b.record();o=fn();e.record();e.synchronize();v=float(b.elapsed_time(e));del o;return v

@torch.no_grad()
def main():
    observed=source_hash()
    if observed!=EXPECTED_HASH:raise RuntimeError(f"source drift: {observed}")
    data=generate_input(640,512,2,benchmark_input_seed(1029),"dense");old=base.owned_n312;base.owned_n312=owned
    try:
        output=base.candidate(data);checker=list(check_implementation(data,output));sub.custom_kernel(data);base.candidate(data);torch.cuda.synchronize();a=[];c=[];s=[]
        for i in range(28):
            order=(False,True) if not i&1 else (True,False);row={}
            for enabled in order:row[enabled]=elapsed(lambda enabled=enabled:base.candidate(data) if enabled else sub.custom_kernel(data))
            a.append(row[False]);c.append(row[True]);s.append(row[False]-row[True])
    finally:base.owned_n312=old
    timing={"base_median_ms":statistics.median(a),"candidate_median_ms":statistics.median(c),"paired_saving_median_ms":statistics.median(s),"wins":sum(x>0 for x in s),"pairs":len(s),"base_samples_ms":a,"candidate_samples_ms":c,"paired_savings_ms":s}
    result={"experiment":"E980 n312 TF32 replay","submission_sha256":observed,"checker":checker,"timing":timing,"decision":"CONTINUE_MERGE_REPAIR" if timing["paired_saving_median_ms"]>=0 else "NO_GO","submission_sha256_at_finish":source_hash(),"submission_modified":False};OUTPUT.write_text(json.dumps(result,indent=2)+"\n");print(json.dumps(result,indent=2),flush=True)

if __name__=="__main__":main()
