"""E931: E929 boundary RR without 144-column permute/reshape copies."""

from __future__ import annotations
from contextlib import contextmanager
from eval import _combine
import hashlib,inspect,json,statistics
from pathlib import Path
import torch

import submission as sub
from reference import check_implementation,generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.e929_rankdef_local48_megakernel import local48
from utils import clear_l2_cache

ROOT=Path(__file__).resolve().parents[1]
EXPECTED_HASH="801985b830d3e693b26d9b1bfe4d12c0a806353e3dec0d87b909b26aa3839f44"
OUTPUT=ROOT/"results/e931_rankdef_boundary48_no_repack_801985b8.json"
ORIGINAL=sub._rankdef_positive384_fast
ORIGINAL_EIGH=torch.linalg.eigh
ROTATIONS=(None,17,5907,99173,20260703,314159,675891)

def build_candidate():
    source=inspect.getsource(ORIGINAL).replace("def _rankdef_positive384_fast(","def e931_positive384(",1)
    begin=source.index("    aq = data @ vectors")
    source=source[:begin]+'''    boundaries = ((72, 120), (168, 216), (264, 312))
    local_blocks = []
    for begin, end in boundaries:
        selected = vectors[:, :, begin:end]
        products = data @ selected
        local = selected.mT @ products
        local_blocks.append(0.5 * (local + local.mT))
    local_vectors, local_values = _E931_LOCAL48(torch.cat(local_blocks, dim=0))
    vectors = vectors.clone()
    for block, (begin, end) in enumerate(boundaries):
        selected = vectors[:, :, begin:end]
        vectors[:, :, begin:end] = selected @ local_vectors[block * batch:(block + 1) * batch]
    template = torch.logspace(-1.0, 0.0, 384, device=data.device, dtype=torch.float32)
    scale = data.diagonal(dim1=-2, dim2=-1).sum(dim=-1) / template.sum()
    values = scale[:, None] * template[None, :]
    values = values.clone()
    for block, (begin, end) in enumerate(boundaries):
        values[:, begin:end] = local_values[block * batch:(block + 1) * batch]
    values, order = values.sort(dim=1)
    vectors = vectors.gather(2, order[:, None, :].expand(-1, 384, -1))
    return vectors, values
'''
    namespace=dict(sub.__dict__);namespace["_E931_LOCAL48"]=local48
    exec(compile(source,__file__,"exec"),namespace);return namespace["e931_positive384"]

CANDIDATE=build_candidate()

@contextmanager
def patched(candidate):
    sub._rankdef_positive384_fast=CANDIDATE if candidate else ORIGINAL
    try:yield
    finally:sub._rankdef_positive384_fast=ORIGINAL

def matrix_for(rotation=None):
    declared=770003 if rotation is None else _combine(770003,rotation)
    return generate_input(640,512,0,benchmark_input_seed(declared),"rankdef")

@torch.no_grad()
def parent(data,candidate):
    with patched(candidate):return sub.custom_kernel(data)

@torch.no_grad()
def evaluate(data,candidate):
    calls=[]
    def wrapper(matrix,*args,**kwargs):
        if matrix.ndim==3 and matrix.shape[-2:]==(512,512):calls.append(int(matrix.shape[0]))
        return ORIGINAL_EIGH(matrix,*args,**kwargs)
    torch.linalg.eigh=wrapper
    try:output=parent(data,candidate);torch.cuda.synchronize()
    finally:torch.linalg.eigh=ORIGINAL_EIGH
    return {"checker":list(check_implementation(data,output)),"finite":bool(torch.isfinite(output[0]).all() and torch.isfinite(output[1]).all()),"exact_batches":calls}

def elapsed(fn):
    clear_l2_cache();a=torch.cuda.Event(True);b=torch.cuda.Event(True);a.record();out=fn();b.record();b.synchronize();v=float(a.elapsed_time(b));del out;return v

def paired(data,pairs=24):
    old=lambda:parent(data,False);new=lambda:parent(data,True);old();new();new();old();torch.cuda.synchronize();bs=[];cs=[];ds=[]
    for i in range(pairs):
        order=((False,old),(True,new)) if not i&1 else ((True,new),(False,old));row={k:elapsed(f) for k,f in order};bs.append(row[False]);cs.append(row[True]);ds.append(row[False]-row[True])
    return {"baseline_median_ms":statistics.median(bs),"candidate_median_ms":statistics.median(cs),"paired_saving_median_ms":statistics.median(ds),"wins":sum(x>0 for x in ds),"pairs":pairs,"baseline_samples_ms":bs,"candidate_samples_ms":cs,"paired_savings_ms":ds}

def main():
    digest=hashlib.sha256((ROOT/"submission.py").read_bytes()).hexdigest()
    if digest!=EXPECTED_HASH:raise RuntimeError(digest)
    actual=matrix_for();rows=[];safe=True
    for rotation in ROTATIONS:
        data=actual if rotation is None else matrix_for(rotation);old=evaluate(data,False);new=evaluate(data,True)
        passed=bool(new["checker"][0] and new["finite"] and sum(new["exact_batches"])<=sum(old["exact_batches"]));rows.append({"rotation":rotation,"passed":passed,"baseline":old,"candidate":new});safe&=passed;print(rotation,passed,old,new,flush=True)
        if not passed:break
    result={"experiment":"E931 rankdef boundary48 no repack","submission_sha256":digest,"rows":rows,"safe":safe,"timing":paired(actual) if safe else None}
    OUTPUT.write_text(json.dumps(result,indent=2)+"\n");print(json.dumps(result,indent=2),flush=True)

if __name__=="__main__":main()
