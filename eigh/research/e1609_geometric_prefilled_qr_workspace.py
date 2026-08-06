"""E1609: E1603 plus direct final range-GEMM output into the full-LD QR workspace."""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import inspect
import json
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
OUTPUT=ROOT/"results/e1609_geometric_prefilled_qr_workspace.json"
ORIGINAL=sub._lowrank_geometric352_eigh
SPEC=(60,1024,0,780007,"lapack_dense_geometric_spectrum")
ROTATIONS=(17,5907,99173,20260703,314159,675891,271828,999)


def digest(): return hashlib.sha256((ROOT/"submission.py").read_bytes()).hexdigest()


def make_prefilled_completion():
    source=inspect.getsource(sub._active352_completion)
    old='''def _active352_completion (matrix :torch .Tensor )->torch .Tensor :
    batch =matrix .shape [0 ]
    h =torch .empty ((batch ,1024 ,1024 ),device =matrix .device )
    h [:,:,:352 ]=matrix 
'''
    new='''def _e1609_active352_completion_prefilled (h :torch .Tensor )->torch .Tensor :
    matrix =h
    batch =h .shape [0 ]
'''
    if source.count(old)!=1: raise RuntimeError(("completion",source.count(old)))
    scope=dict(sub.__dict__); exec(source.replace(old,new,1),scope)
    return scope["_e1609_active352_completion_prefilled"]


PREFILLED_COMPLETION=make_prefilled_completion()


def make_candidate():
    source=inspect.getsource(ORIGINAL)
    old_seed="eye =torch .eye (n ,device =data .device ).expand (batch ,-1 ,-1 )\n    basis =eye [:,:,:rank ].clone ()"
    if source.count(old_seed)!=1: raise RuntimeError(("seed",source.count(old_seed)))
    source=source.replace(old_seed,"basis =data [:,:,:rank ]",1)
    product="basis =data @(data @basis )"
    if source.count(product)!=2: raise RuntimeError(("products",source.count(product)))
    source=source.replace(product,"basis =data @basis",1)
    final='''basis =data @(data @basis )
        torch .set_float32_matmul_precision ("highest")
        full_basis =_active352_completion (basis .contiguous ())'''
    direct='''inner =data @basis
        h =torch .empty ((batch ,n ,n ),device =data .device ,dtype =data .dtype )
        torch .bmm (data ,inner ,out =h [:,:,:rank ])
        torch .set_float32_matmul_precision ("highest")
        full_basis =_e1609_active352_completion_prefilled (h )'''
    if source.count(final)!=1: raise RuntimeError(("final",source.count(final)))
    source=source.replace(final,direct,1)
    scope=dict(sub.__dict__); scope["_e1609_active352_completion_prefilled"]=PREFILLED_COMPLETION
    exec(source,scope); return scope["_lowrank_geometric352_eigh"]


CANDIDATE=make_candidate()


@contextmanager
def patched(enabled):
    sub._lowrank_geometric352_eigh=CANDIDATE if enabled else ORIGINAL
    try: yield
    finally: sub._lowrank_geometric352_eigh=ORIGINAL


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


def paired(data,pairs=48):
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
    result={"experiment":"E1609 geometric prefilled QR workspace","submission_sha256":digest(),"public":public,"timing":timing,"rotations":[]}
    print(public,timing,flush=True); del data,pristine,old,new
    if safe and timing["paired_saving_median_ms"]>=0.12:
        for rotation in ROTATIONS:
            data=make_data(rotation); old,new=run(data,False),run(data,True)
            row={"rotation":rotation,"checker":list(check_implementation(data,new)),
                 "vectors_bitwise":bool(torch.equal(old[0],new[0])),"values_bitwise":bool(torch.equal(old[1],new[1]))}
            result["rotations"].append(row); print("rotation",row,flush=True); del data,old,new
    promote=bool(len(result["rotations"])==len(ROTATIONS) and all(row["checker"][0] and row["vectors_bitwise"] and row["values_bitwise"] for row in result["rotations"]))
    result.update({"decision":"PROMOTE" if promote else "NO_GO","submission_sha256_at_finish":digest(),"submission_modified":False})
    OUTPUT.write_text(json.dumps(result,indent=2)+"\n")


if __name__=="__main__": main()
