"""E930: correctness/performance frontier for narrower fixed RR windows."""

from __future__ import annotations
from contextlib import contextmanager
import hashlib,json,statistics
from pathlib import Path
import torch

import submission as sub
from reference import check_implementation,generate_input
from research.benchmark_inputs import benchmark_input_seed
from research import e927_rankdef_boundary_rayleigh as boundary
from utils import clear_l2_cache

ROOT=Path(__file__).resolve().parents[1]
EXPECTED_HASH="801985b830d3e693b26d9b1bfe4d12c0a806353e3dec0d87b909b26aa3839f44"
OUTPUT=ROOT/"results/e930_rankdef_narrow_boundary_screen_801985b8.json"
ORIGINAL=sub._rankdef_positive384_fast
CANDIDATES={w:boundary.build_candidate(w) for w in (12,16,18,20,22)}

@contextmanager
def patched(width):
    sub._rankdef_positive384_fast=ORIGINAL if width is None else CANDIDATES[width]
    try:yield
    finally:sub._rankdef_positive384_fast=ORIGINAL

@torch.no_grad()
def parent(data,width):
    with patched(width):return sub.custom_kernel(data)

def elapsed(fn):
    clear_l2_cache();a=torch.cuda.Event(True);b=torch.cuda.Event(True)
    a.record();out=fn();b.record();b.synchronize();value=float(a.elapsed_time(b));del out;return value

def paired(data,width,pairs=12):
    old=lambda:parent(data,None);new=lambda:parent(data,width)
    old();new();new();old();torch.cuda.synchronize();bs=[];cs=[];ds=[]
    for i in range(pairs):
        order=((False,old),(True,new)) if not i&1 else ((True,new),(False,old))
        row={label:elapsed(fn) for label,fn in order};bs.append(row[False]);cs.append(row[True]);ds.append(row[False]-row[True])
    return {"baseline_median_ms":statistics.median(bs),"candidate_median_ms":statistics.median(cs),"paired_saving_median_ms":statistics.median(ds),"wins":sum(x>0 for x in ds),"pairs":pairs,"baseline_samples_ms":bs,"candidate_samples_ms":cs,"paired_savings_ms":ds}

def main():
    digest=hashlib.sha256((ROOT/"submission.py").read_bytes()).hexdigest()
    if digest!=EXPECTED_HASH:raise RuntimeError(digest)
    data=generate_input(640,512,0,benchmark_input_seed(770003),"rankdef")
    rows={}
    for width in CANDIDATES:
        output=parent(data,width);torch.cuda.synchronize()
        checker=list(check_implementation(data,output));finite=bool(torch.isfinite(output[0]).all() and torch.isfinite(output[1]).all())
        timing=paired(data,width) if checker[0] and finite else None
        rows[str(width)]={"checker":checker,"finite":finite,"timing":timing}
        print(width,checker,timing,flush=True)
    result={"experiment":"E930 narrow boundary screen","submission_sha256":digest,"rows":rows}
    OUTPUT.write_text(json.dumps(result,indent=2)+"\n");print(json.dumps(result,indent=2),flush=True)

if __name__=="__main__":main()
