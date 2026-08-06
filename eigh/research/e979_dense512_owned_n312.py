"""E979: owned n312 leaf and raw adaptive-rank dense512 screen."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import statistics

import torch

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


ROOT=Path(__file__).resolve().parents[1]
EXPECTED_HASH="bad6f6e3da4ff4d71bbcea4aaf3063f695f78b45429f917bfb1194ecec34e1d4"
OUTPUT=ROOT/"results/e979_dense512_owned_n312_bad6f6e3.json"
N=312
REDUCE_NAME="e979_reduce312_singlecta"
SOLVE_NAME="e979_solve312_cluster2"
TRI=N*(N+1)//2
REDUCE_SHARED=(TRI+2*4*N+N+32+2*4)*4
SOLVE_SHARED=(TRI+5*N+16)*4


def source_hash(): return hashlib.sha256((ROOT/"submission.py").read_bytes()).hexdigest()


@sub.memo(maxsize=1)
def reduce_kernel():
    source=sub._e147_reduce320_source()
    source=source.replace("constexpr int N=320,TRI=N*(N+1)/2,B=4;","constexpr int N=312,TRI=N*(N+1)/2,B=4;")
    source=source.replace(sub._E147_REDUCE320_NAME,REDUCE_NAME)
    if "N=320" in source: raise RuntimeError("unreplaced n320 reduction anchor")
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source,REDUCE_NAME),REDUCE_NAME)


@sub.memo(maxsize=1)
def solve_kernel():
    source=sub._e147_solve320_source()
    source=source.replace("constexpr int N = 320;","constexpr int N = 312;")
    source=source.replace("constexpr int HALF = 160;","constexpr int HALF = 156;")
    source=source.replace(sub._E147_SOLVE320_NAME,SOLVE_NAME)
    source=sub._parallelize_n176_adjacent_mgs(source)
    if source.count("local_eigen += 16")!=1: raise RuntimeError("parallel MGS anchor changed")
    source=source.replace("local_eigen += 16","local_eigen += 32",1)
    if "N = 320" in source or "HALF = 160" in source: raise RuntimeError("unreplaced n320 solve anchor")
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source,SOLVE_NAME),SOLVE_NAME)


@torch.no_grad()
def owned_n312(matrix):
    batch=matrix.shape[0]
    vectors=torch.empty_like(matrix); values=torch.empty((batch,N),device=matrix.device)
    saved=torch.empty_like(matrix); diagonal=torch.empty_like(values); off=torch.empty_like(values)
    timers=torch.empty((batch,5),device=matrix.device,dtype=torch.int64)
    reduce_kernel().launch((batch,1,1),(1024,1,1),(matrix,saved,diagonal,off,timers),shared_mem=REDUCE_SHARED)
    solve_kernel().launch((batch*2,1,1),(512,1,1),(saved,diagonal,off,vectors,values,timers),shared_mem=SOLVE_SHARED)
    return sub._tensor_wy_backtransform_saved_(vectors,saved),values


@torch.no_grad()
def candidate(data):
    batch,n,_=data.shape; previous=torch.get_float32_matmul_precision();torch.set_float32_matmul_precision("high")
    try:
        basis=sub.normalize_columns_(data@data[:,:,:N])
        padded=torch.empty((batch,n,320),device=data.device);padded[:,:,:N]=basis
        eye=torch.eye(n,device=data.device);padded[:,:,N:]=eye[:,N:320]
        complete=sub.mixed_qr_active(padded.contiguous(),complete=True,module=None)
        top=complete[:,:,:N];tail=complete[:,:,N:]
        rotation,top_values=owned_n312(top.mT@data@top)
        vectors=torch.cat((top@rotation,tail),dim=2)
        values=torch.cat((top_values,torch.zeros((batch,n-N),device=data.device)),dim=1)
        gram=vectors.mT@vectors;gram.mul_(-0.5);gram.diagonal(dim1=-2,dim2=-1).add_(1.5);vectors=vectors@gram
        values,order=values.sort(1);vectors=vectors.gather(2,order[:,None,:].expand(-1,n,-1))
        return vectors,values
    finally: torch.set_float32_matmul_precision(previous)


def elapsed(function):
    clear_l2_cache();begin=torch.cuda.Event(True);end=torch.cuda.Event(True);begin.record();output=function();end.record();end.synchronize();value=float(begin.elapsed_time(end));del output;return value


@torch.no_grad()
def main():
    observed=source_hash()
    if observed!=EXPECTED_HASH: raise RuntimeError(f"source drift: {observed}")
    data=generate_input(640,512,2,benchmark_input_seed(1029),"dense")
    projected=torch.randn((640,N,N),device=data.device);projected=0.5*(projected+projected.mT)
    leaf=owned_n312(projected); leaf_check=list(check_implementation(projected,leaf));del projected,leaf
    output=candidate(data);checker=list(check_implementation(data,output))
    sub.custom_kernel(data);candidate(data);torch.cuda.synchronize()
    base=[];new=[];savings=[]
    for index in range(24):
        order=(False,True) if not index&1 else (True,False);row={}
        for enabled in order: row[enabled]=elapsed(lambda enabled=enabled:candidate(data) if enabled else sub.custom_kernel(data))
        base.append(row[False]);new.append(row[True]);savings.append(row[False]-row[True])
    timing={"base_median_ms":statistics.median(base),"candidate_median_ms":statistics.median(new),"paired_saving_median_ms":statistics.median(savings),"wins":sum(x>0 for x in savings),"pairs":len(savings),"base_samples_ms":base,"candidate_samples_ms":new,"paired_savings_ms":savings}
    result={"experiment":"E979 owned n312 raw dense512","submission_sha256":observed,"leaf_checker":leaf_check,"checker":checker,"timing":timing,"decision":"CONTINUE_REPAIR" if timing["paired_saving_median_ms"]>=0.5 else "NO_GO","submission_sha256_at_finish":source_hash(),"submission_modified":False}
    OUTPUT.write_text(json.dumps(result,indent=2)+"\n");print(json.dumps(result,indent=2),flush=True)


if __name__=="__main__":main()
