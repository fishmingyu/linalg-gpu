"""E1606: reorder value-routes so exact/band and dense/PSD share packed views."""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import inspect
import json
import math
from pathlib import Path
import statistics

import torch

import submission as sub
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


ROOT=Path(__file__).resolve().parents[1]
EXPECTED="7efd73881f2c2b365c0658dba9e3e9b360e70e0867223e402b1073f6c0721ad1"
OUTPUT=ROOT/"results/e1606_mixed512_route_locality_workspace.json"
ORIGINAL_SCHEDULE=sub._mixed512_eigh_scheduled
ORIGINAL_EXACT=sub._mixed512_owned_exact_packed
ORIGINAL_E214=sub._e214_band32_to_tridiagonal_n512
ORIGINAL_E1214=sub._e1214_band32_to_tridiagonal_n512
ORIGINAL_REPLAY=sub._e243_band32_sparse_wy_replay
SPEC=(640,512,2,770001,"mixed")
ROTATIONS=(17,5907,99173,20260703,314159,675891,271828,999)


def digest(): return hashlib.sha256((ROOT/"submission.py").read_bytes()).hexdigest()


def replace_once(function,name,old,new,scope=None):
    source=inspect.getsource(function)
    if source.count(old)!=1: raise RuntimeError((name,source.count(old)))
    namespace=dict(sub.__dict__) if scope is None else dict(scope)
    exec(source.replace(old,new,1),namespace)
    return namespace[name]


CANDIDATE_E214=replace_once(ORIGINAL_E214,"_e214_band32_to_tridiagonal_n512","output =matrix .clone ()","output =matrix")
CANDIDATE_E1214=replace_once(ORIGINAL_E1214,"_e1214_band32_to_tridiagonal_n512","output =matrix .clone ()","output =matrix")
CANDIDATE_REPLAY=replace_once(ORIGINAL_REPLAY,"_e243_band32_sparse_wy_replay","output =vectors .clone ()","output =vectors")


def make_exact():
    source=inspect.getsource(ORIGINAL_EXACT)
    scope=dict(sub.__dict__)
    scope.update({"_e214_band32_to_tridiagonal_n512":CANDIDATE_E214,
                  "_e1214_band32_to_tridiagonal_n512":CANDIDATE_E1214,
                  "_e243_band32_sparse_wy_replay":CANDIDATE_REPLAY})
    exec(source,scope)
    return scope["_mixed512_owned_exact_packed"]


CANDIDATE_EXACT=make_exact()


def make_schedule():
    source=inspect.getsource(ORIGINAL_SCHEDULE)
    old_route='''    _e185_mixed512_route_ids_kernel [(1 ,)](stats ,route_ids ,counts_device ,batch =batch ,BLOCK =triton .next_power_of_2 (batch ),num_warps =8 ,num_stages =1 ,)
    _ ,order =torch .sort (route_ids )
    packed =data .index_select (0 ,order )
    counts =[int (value )for value in counts_device .cpu ().tolist ()]
'''
    new_route='''    _e185_mixed512_route_ids_kernel [(1 ,)](stats ,route_ids ,counts_device ,batch =batch ,BLOCK =triton .next_power_of_2 (batch ),num_warps =8 ,num_stages =1 ,)
    route_remap =torch .tensor ((0 ,1 ,3 ,2 ,4 ,6 ,7 ,5 ,8 ),device =data .device ,dtype =torch .int32 )
    count_order =torch .tensor ((0 ,1 ,3 ,2 ,4 ,7 ,5 ,6 ,8 ),device =data .device ,dtype =torch .int64 )
    route_ids =route_remap [route_ids .to (torch .int64 )]
    counts_device =counts_device .index_select (0 ,count_order )
    _ ,order =torch .sort (route_ids )
    packed =data .index_select (0 ,order )
    counts =[int (value )for value in counts_device .cpu ().tolist ()]
'''
    if source.count(old_route)!=1: raise RuntimeError(("route",source.count(old_route)))
    source=source.replace(old_route,new_route,1)
    old_groups="(lowrank_input ,unknown_input ,spectrum_input ,band_input ,dense_input ,repeated_input ,clustered_input ,psd_input ,rowscale_input ,)=groups"
    new_groups="(lowrank_input ,unknown_input ,band_input ,spectrum_input ,dense_input ,psd_input ,repeated_input ,clustered_input ,rowscale_input ,)=groups"
    if source.count(old_groups)!=1: raise RuntimeError(("groups",source.count(old_groups)))
    source=source.replace(old_groups,new_groups,1)
    old_unified="unified_input =torch .cat ((dense_input ,psd_input ),dim =0 )"
    new_unified="unified_input =packed [starts [4 ]:starts [6 ]]"
    if source.count(old_unified)!=1: raise RuntimeError(("unified",source.count(old_unified)))
    source=source.replace(old_unified,new_unified,1)
    old_outputs="routed_outputs =(lowrank_output ,dense_exact_output ,spectrum_output ,band_output ,dense_output ,repeated_output ,clustered_output ,psd_output ,rowscale_output ,)"
    new_outputs="routed_outputs =(lowrank_output ,dense_exact_output ,band_output ,spectrum_output ,dense_output ,psd_output ,repeated_output ,clustered_output ,rowscale_output ,)"
    if source.count(old_outputs)!=1: raise RuntimeError(("outputs",source.count(old_outputs)))
    source=source.replace(old_outputs,new_outputs,1)
    scope=dict(sub.__dict__); scope["_mixed512_owned_exact_packed"]=CANDIDATE_EXACT
    exec(source,scope)
    return scope["_mixed512_eigh_scheduled"]


CANDIDATE_SCHEDULE=make_schedule()


@contextmanager
def patched(enabled):
    sub._e214_band32_to_tridiagonal_n512=CANDIDATE_E214 if enabled else ORIGINAL_E214
    sub._e1214_band32_to_tridiagonal_n512=CANDIDATE_E1214 if enabled else ORIGINAL_E1214
    sub._e243_band32_sparse_wy_replay=CANDIDATE_REPLAY if enabled else ORIGINAL_REPLAY
    sub._mixed512_owned_exact_packed=CANDIDATE_EXACT if enabled else ORIGINAL_EXACT
    sub._mixed512_eigh_scheduled=CANDIDATE_SCHEDULE if enabled else ORIGINAL_SCHEDULE
    try: yield
    finally:
        sub._e214_band32_to_tridiagonal_n512=ORIGINAL_E214
        sub._e1214_band32_to_tridiagonal_n512=ORIGINAL_E1214
        sub._e243_band32_sparse_wy_replay=ORIGINAL_REPLAY
        sub._mixed512_owned_exact_packed=ORIGINAL_EXACT
        sub._mixed512_eigh_scheduled=ORIGINAL_SCHEDULE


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
    result={"experiment":"E1606 mixed512 route locality workspace","submission_sha256":digest(),"public":public,"timing":timing,"rotations":[]}
    print(public,timing,flush=True); del data,pristine,old,new
    if safe and timing["paired_saving_median_ms"]>=0.15:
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
