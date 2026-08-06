"""E1607: expose exact dense/band ordering in the top-level mixed1024 pack."""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import inspect
import json
import math
from pathlib import Path
import statistics

import torch
import triton
import triton.language as tl

import submission as sub
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


ROOT=Path(__file__).resolve().parents[1]
EXPECTED="7efd73881f2c2b365c0658dba9e3e9b360e70e0867223e402b1073f6c0721ad1"
OUTPUT=ROOT/"results/e1607_mixed1024_top_level_exact_grouping.json"
ORIGINAL_SCHEDULE=sub._mixed_1024_repeated_partitioned
ORIGINAL_DENSE=sub._e1332_dense_to_band32
ORIGINAL_CHASE=sub._e549_band32_to_tridiagonal_n1024
SPEC=(60,1024,2,770002,"mixed")
ROTATIONS=(17,5907,99173,20260703,314159,675891,271828,999)


def digest(): return hashlib.sha256((ROOT/"submission.py").read_bytes()).hexdigest()


def replace_once(function,name,old,new):
    source=inspect.getsource(function)
    if source.count(old)!=1: raise RuntimeError((name,source.count(old)))
    scope=dict(sub.__dict__); exec(source.replace(old,new,1),scope)
    return scope[name]


CANDIDATE_DENSE=replace_once(ORIGINAL_DENSE,"_e1332_dense_to_band32","reduced =matrix .clone ()","reduced =matrix")
CANDIDATE_CHASE=replace_once(ORIGINAL_CHASE,"_e549_band32_to_tridiagonal_n1024","output =matrix .clone ()","output =matrix")


@triton.jit
def refine_exact_key_kernel(route,native,key,dense_exact_count,batch:tl.constexpr,BLOCK:tl.constexpr):
    index=tl.arange(0,BLOCK); valid=index<batch
    old=tl.load(route+index,mask=valid,other=0)
    is_native=tl.load(native+index,mask=valid,other=0).to(tl.int1)
    exact=old==3
    refined=tl.where(exact & is_native,4,old)
    tl.store(key+index,refined,mask=valid)
    tl.store(dense_exact_count,tl.sum(tl.where(valid & exact & ~is_native,1,0),axis=0))


def make_grouped_exact():
    source=inspect.getsource(sub._e549_owned_exact1024)
    header="def _e549_owned_exact1024 (matrix :torch .Tensor ):"
    if source.count(header)!=1: raise RuntimeError("header")
    source=source.replace(header,"def _e1607_owned_exact1024_grouped (matrix :torch .Tensor ,dense_count :int ):",1)
    begin=source.index("    native_band =")
    end=source.index("    tridiagonal ,reflectors",begin)
    front='''    band =matrix
    if dense_count :
        _,panels =dense_to_band32 (band [:dense_count ],precision ="tf32",save_panels =True ,symmetric_update =True ,cluster_gram =True ,)
    else :
        panels =[]
'''
    source=source[:begin]+front+source[end:]
    tail=source.index("    dense_vectors =vectors [:dense_count ]")
    source=source[:tail]+"    return vectors ,values\n"
    dense_source=inspect.getsource(sub.dense_to_band32)
    dense_scope=dict(sub.__dict__); dense_scope["_e1332_dense_to_band32"]=CANDIDATE_DENSE
    exec(dense_source,dense_scope)
    scope=dict(sub.__dict__)
    scope["dense_to_band32"]=dense_scope["dense_to_band32"]
    scope["_e549_band32_to_tridiagonal_n1024"]=CANDIDATE_CHASE
    exec(source,scope)
    return scope["_e1607_owned_exact1024_grouped"]


GROUPED_EXACT=make_grouped_exact()


def make_schedule():
    source=inspect.getsource(ORIGINAL_SCHEDULE)
    old='''    _e1240_mixed1024_route_ids_kernel [(1 ,)](stats ,repeated ,route ,counts_device ,batch =batch ,STATS_STRIDE =stats .stride (0 ),BLOCK =triton .next_power_of_2 (batch ),num_warps =4 ,num_stages =1 ,)
    counts =[int (value )for value in counts_device .cpu ().tolist ()]
    _ ,order =torch .sort (route )
'''
    new='''    _e1240_mixed1024_route_ids_kernel [(1 ,)](stats ,repeated ,route ,counts_device ,batch =batch ,STATS_STRIDE =stats .stride (0 ),BLOCK =triton .next_power_of_2 (batch ),num_warps =4 ,num_stages =1 ,)
    native_band =_e549_native_band32_mask (data )
    refined_route =torch .empty_like (route )
    dense_exact_device =torch .empty ((1 ,),device =data .device ,dtype =torch .int32 )
    _e1607_refine_exact_key_kernel [(1 ,)](route ,native_band ,refined_route ,dense_exact_device ,batch =batch ,BLOCK =triton .next_power_of_2 (batch ),num_warps =4 ,num_stages =1 )
    counts =[int (value )for value in counts_device .cpu ().tolist ()]
    dense_exact_count =int (dense_exact_device .item ())
    _ ,order =torch .sort (refined_route )
'''
    if source.count(old)!=1: raise RuntimeError(("route",source.count(old)))
    source=source.replace(old,new,1)
    old_call="exact_output =_e549_owned_exact1024 (exact_input )"
    new_call="exact_output =_e1607_owned_exact1024_grouped (exact_input ,dense_exact_count )"
    if source.count(old_call)!=1: raise RuntimeError(("call",source.count(old_call)))
    source=source.replace(old_call,new_call,1)
    scope=dict(sub.__dict__)
    scope["_e1607_refine_exact_key_kernel"]=refine_exact_key_kernel
    scope["_e1607_owned_exact1024_grouped"]=GROUPED_EXACT
    exec(source,scope)
    return scope["_mixed_1024_repeated_partitioned"]


CANDIDATE_SCHEDULE=make_schedule()


@contextmanager
def patched(enabled):
    sub._e1332_dense_to_band32=CANDIDATE_DENSE if enabled else ORIGINAL_DENSE
    sub._e549_band32_to_tridiagonal_n1024=CANDIDATE_CHASE if enabled else ORIGINAL_CHASE
    sub._mixed_1024_repeated_partitioned=CANDIDATE_SCHEDULE if enabled else ORIGINAL_SCHEDULE
    try: yield
    finally:
        sub._e1332_dense_to_band32=ORIGINAL_DENSE
        sub._e549_band32_to_tridiagonal_n1024=ORIGINAL_CHASE
        sub._mixed_1024_repeated_partitioned=ORIGINAL_SCHEDULE


@torch.no_grad()
def run(data,enabled):
    with patched(enabled): return sub.custom_kernel(data)


def make_data(rotation=None):
    batch,n,cond,declared,case=SPEC
    if rotation is not None: declared=_combine(declared,rotation)
    return generate_input(batch,n,cond,benchmark_input_seed(declared),case)


def elapsed(fn):
    clear_l2_cache(); begin,end=torch.cuda.Event(True),torch.cuda.Event(True)
    begin.record(); output=fn(); end.record(); end.synchronize()
    value=float(begin.elapsed_time(end)); del output
    return value


def paired(data,pairs=40):
    functions={"production":lambda:run(data,False),"candidate":lambda:run(data,True)}
    for fn in functions.values(): fn()
    torch.cuda.synchronize(); samples={name:[] for name in functions}
    for index in range(pairs):
        order=tuple(functions) if index%2==0 else tuple(reversed(functions))
        for name in order: samples[name].append(elapsed(functions[name]))
    saving=[a-b for a,b in zip(samples["production"],samples["candidate"])]
    return {"medians_ms":{name:statistics.median(row) for name,row in samples.items()},
            "paired_saving_median_ms":statistics.median(saving),"wins":sum(value>0 for value in saving),"pairs":pairs}


def main():
    if digest()!=EXPECTED: raise RuntimeError(digest())
    data=make_data(); pristine=data.clone(); old,new=run(data,False),run(data,True)
    public={"checker":list(check_implementation(data,new)),"input_unchanged":bool(torch.equal(data,pristine)),
            "vectors_bitwise":bool(torch.equal(old[0],new[0])),"values_bitwise":bool(torch.equal(old[1],new[1])),
            "vectors_max_abs":float((old[0]-new[0]).abs().amax()),"values_max_abs":float((old[1]-new[1]).abs().amax())}
    safe=public["checker"][0] and public["input_unchanged"] and public["vectors_bitwise"] and public["values_bitwise"]
    timing=paired(data) if safe else None
    result={"experiment":"E1607 mixed1024 top-level exact grouping","submission_sha256":digest(),"public":public,"timing":timing,"rotations":[]}
    print(public,timing,flush=True); del data,pristine,old,new
    if safe and timing["paired_saving_median_ms"]>=0.20:
        for rotation in ROTATIONS:
            data=make_data(rotation); pristine=data.clone(); old,new=run(data,False),run(data,True)
            row={"rotation":rotation,"checker":list(check_implementation(data,new)),"input_unchanged":bool(torch.equal(data,pristine)),
                 "vectors_bitwise":bool(torch.equal(old[0],new[0])),"values_bitwise":bool(torch.equal(old[1],new[1]))}
            result["rotations"].append(row); print("rotation",row,flush=True); del data,pristine,old,new
    promote=bool(len(result["rotations"])==len(ROTATIONS) and all(row["checker"][0] and row["input_unchanged"] and row["vectors_bitwise"] and row["values_bitwise"] for row in result["rotations"]))
    if timing: result["row_log_gain"]=math.log(timing["medians_ms"]["production"]/timing["medians_ms"]["candidate"])
    result.update({"decision":"PROMOTE" if promote else "NO_GO","submission_sha256_at_finish":digest(),"submission_modified":False})
    OUTPUT.write_text(json.dumps(result,indent=2)+"\n")


if __name__=="__main__": main()
