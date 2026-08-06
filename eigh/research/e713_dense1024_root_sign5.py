"""Pure dense1024: six to five root FP16 sign iterations."""

from __future__ import annotations

import contextlib, hashlib, inspect, json, statistics
from pathlib import Path
import torch
import submission as sub
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache

ROOT=Path(__file__).resolve().parents[1]
EXPECTED_HASH="344b744cd16ec620e1b46703066e0f911f00780e00a359e1570427872a480b27"
ORIGINAL=sub._dense_1024_specialized
ROTATIONS=(None,17,5907,99173,20260703)

def source_hash():return hashlib.sha256((ROOT/"submission.py").read_bytes()).hexdigest()

def build_candidate():
    source=inspect.getsource(ORIGINAL).replace(
        "def _dense_1024_specialized(","def e713_dense1024_root_sign5(",1)
    if source.count("            root_sign=6,\n")!=1:raise RuntimeError("root sign anchor changed")
    source=source.replace("            root_sign=6,\n","            root_sign=5,\n",1)
    namespace=dict(sub.__dict__);exec(compile(source,__file__,"exec"),namespace)
    return namespace["e713_dense1024_root_sign5"]

CANDIDATE=build_candidate()

@contextlib.contextmanager
def patched(candidate):
    sub._dense_1024_specialized=CANDIDATE if candidate else ORIGINAL
    try:yield
    finally:sub._dense_1024_specialized=ORIGINAL

def matrix_for(rotation=None):
    declared=75342 if rotation is None else _combine(75342,rotation)
    return generate_input(60,1024,2,benchmark_input_seed(declared),"dense")

@torch.no_grad()
def parent(matrix,candidate):
    with patched(candidate):return sub.custom_kernel(matrix)

def elapsed(fn):
    clear_l2_cache();a=torch.cuda.Event(True);b=torch.cuda.Event(True);a.record();o=fn();b.record();b.synchronize();del o
    return float(a.elapsed_time(b))

def paired(matrix,pairs=32):
    old=lambda:parent(matrix,False);new=lambda:parent(matrix,True)
    old();new();new();old();torch.cuda.synchronize();a=[];b=[];s=[]
    for i in range(pairs):
        order=((False,old),(True,new));order=tuple(reversed(order)) if i&1 else order;row={}
        for label,fn in order:row[label]=elapsed(fn)
        a.append(row[False]);b.append(row[True]);s.append(row[False]-row[True])
    return {"production_median_ms":statistics.median(a),"candidate_median_ms":statistics.median(b),
            "saving_median_ms":statistics.median(s),"wins":sum(x>0 for x in s),"pairs":pairs,
            "production_samples":a,"candidate_samples":b,"savings":s}

@torch.no_grad()
def main():
    if source_hash()!=EXPECTED_HASH:raise RuntimeError(source_hash())
    checks=[];actual=None;strict=True
    for rotation in ROTATIONS:
        matrix=matrix_for(rotation);actual=matrix if actual is None else actual
        output=parent(matrix,True);check=check_implementation(matrix,output)
        finite=bool(torch.isfinite(output[0]).all() and torch.isfinite(output[1]).all())
        row={"rotation":rotation,"check":check,"finite":finite};checks.append(row);print(row,flush=True)
        strict &= bool(check[0] and finite)
        if not strict:break
    timing=paired(actual) if strict else None
    result={"experiment":"E713 dense1024 root sign 6 to 5","source_hash":source_hash(),
            "checks":checks,"parent32":timing,"decision":"PROMOTE" if timing and
            timing["saving_median_ms"]>=0.3 and timing["wins"]>=24 else "NO_GO"}
    print(json.dumps(result,indent=2),flush=True)
    (ROOT/"results/e713_dense1024_root_sign5.json").write_text(json.dumps(result,indent=2)+"\n")

if __name__=="__main__":main()
