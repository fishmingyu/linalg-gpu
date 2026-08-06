"""E1605: one grouped owned workspace for mixed1024 exact dense+band matrices."""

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


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "7efd73881f2c2b365c0658dba9e3e9b360e70e0867223e402b1073f6c0721ad1"
OUTPUT = ROOT / "results/e1605_mixed1024_single_owned_workspace.json"
ORIGINAL_DENSE = sub._e1332_dense_to_band32
ORIGINAL_CHASE = sub._e549_band32_to_tridiagonal_n1024
ORIGINAL_OWNED = sub._e549_owned_exact1024
SPEC = (60, 1024, 2, 770002, "mixed")
ROTATIONS = (17, 5907, 99173, 20260703, 314159, 675891, 271828, 999)


def digest(): return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def replace_once(function, name, old, new, namespace=None):
    source = inspect.getsource(function)
    if source.count(old) != 1: raise RuntimeError((name, source.count(old)))
    scope = dict(sub.__dict__) if namespace is None else dict(namespace)
    exec(source.replace(old, new, 1), scope)
    return scope[name]


CANDIDATE_DENSE = replace_once(ORIGINAL_DENSE, "_e1332_dense_to_band32",
                               "reduced =matrix .clone ()", "reduced =matrix")
CANDIDATE_CHASE = replace_once(ORIGINAL_CHASE, "_e549_band32_to_tridiagonal_n1024",
                               "output =matrix .clone ()", "output =matrix")


def make_owned():
    source = inspect.getsource(ORIGINAL_OWNED)
    begin = source.index("    native_band =")
    end = source.index("    tridiagonal ,reflectors", begin)
    old_front = source[begin:end]
    new_front = '''    native_band =_e549_native_band32_mask (matrix )
    has_native =bool (native_band .any ())
    if not has_native :
        order =None
        band =matrix
        band ,panels =dense_to_band32 (band ,precision ="tf32",save_panels =True ,symmetric_update =True ,cluster_gram =True ,)
        dense_count =matrix .shape [0 ]
    else :
        dense_indices =torch .nonzero (~native_band ,as_tuple =False ).flatten ()
        band_indices =torch .nonzero (native_band ,as_tuple =False ).flatten ()
        order =torch .cat ((dense_indices ,band_indices ),dim =0 )
        band =matrix .index_select (0 ,order )
        dense_count =dense_indices .numel ()
        if dense_count :
            _,panels =dense_to_band32 (band [:dense_count ],precision ="tf32",save_panels =True ,symmetric_update =True ,cluster_gram =True ,)
        else :
            panels =[]
'''
    source = source[:begin] + new_front + source[end:]
    new_tail = '''    dense_vectors =vectors [:dense_count ]
    if not has_native :
        return dense_vectors ,values
    output_vectors =torch .empty_like (matrix )
    output_values =torch .empty (matrix .shape [:-1 ],device =matrix .device )
    output_vectors [order ]=vectors
    output_values [order ]=values
    return output_vectors ,output_values
'''
    tail_start = source.index("    dense_vectors =vectors [:dense_count ]")
    source = source[:tail_start] + new_tail
    scope = dict(sub.__dict__)
    scope["_e1332_dense_to_band32"] = CANDIDATE_DENSE
    scope["_e549_band32_to_tridiagonal_n1024"] = CANDIDATE_CHASE
    # dense_to_band32 resolves the specialized implementation in its own globals;
    # bind a source-derived wrapper so this owned function reaches the in-place implementation.
    dense_wrapper_source = inspect.getsource(sub.dense_to_band32)
    dense_scope = dict(sub.__dict__); dense_scope["_e1332_dense_to_band32"] = CANDIDATE_DENSE
    exec(dense_wrapper_source, dense_scope)
    scope["dense_to_band32"] = dense_scope["dense_to_band32"]
    exec(source, scope)
    return scope["_e549_owned_exact1024"]


CANDIDATE_OWNED = make_owned()


@contextmanager
def patched(enabled):
    sub._e1332_dense_to_band32 = CANDIDATE_DENSE if enabled else ORIGINAL_DENSE
    sub._e549_band32_to_tridiagonal_n1024 = CANDIDATE_CHASE if enabled else ORIGINAL_CHASE
    sub._e549_owned_exact1024 = CANDIDATE_OWNED if enabled else ORIGINAL_OWNED
    try: yield
    finally:
        sub._e1332_dense_to_band32 = ORIGINAL_DENSE
        sub._e549_band32_to_tridiagonal_n1024 = ORIGINAL_CHASE
        sub._e549_owned_exact1024 = ORIGINAL_OWNED


@torch.no_grad()
def run(data, enabled):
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
    result={"experiment":"E1605 mixed1024 single owned workspace","submission_sha256":digest(),
            "public":public,"timing":timing,"rotations":[]}
    print(public,timing,flush=True); del data,pristine,old,new
    if safe and timing["paired_saving_median_ms"]>=0.10:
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
