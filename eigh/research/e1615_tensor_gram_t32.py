"""E1615: tensor-core TF32x3 Gram followed by the existing exact T32 builder."""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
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
EXPECTED="71ea1cef48cdd8dc56a6169fc39588eba92a5c23be6e74ce2b5f607b250e2e60"
OUTPUT=ROOT/"results/e1615_tensor_gram_t32.json"
ORIGINAL=sub._e834_entry_sharded_gram_t32_kernel
SPEC=(60,1024,2,770002,"mixed")
ROTATIONS=(17,5907,99173,20260703,314159,675891,271828,999)


@triton.jit
def gram32_kernel(panel,gram,panel_rows,panel_batch_stride,precision:tl.constexpr,BLOCK_K:tl.constexpr):
    batch=tl.program_id(0); col=tl.arange(0,32); acc=tl.zeros((32,32),tl.float32)
    for start in tl.range(0,panel_rows,BLOCK_K,num_stages=3):
        k=start+tl.arange(0,BLOCK_K); valid=k<panel_rows
        left=tl.load(panel+batch*panel_batch_stride+col[:,None]*panel_rows+k[None,:],mask=valid[None,:],other=0.0)
        right=tl.load(panel+batch*panel_batch_stride+k[:,None]+col[None,:]*panel_rows,mask=valid[:,None],other=0.0)
        acc+=tl.dot(left,right,input_precision=precision)
    tl.store(gram+batch*32*32+col[:,None]*32+col[None,:],acc)


class Launcher:
    def __init__(self,precision): self.precision=precision; self.scratch={}
    def launch(self,grid,block,args,shared_mem=0):
        panel,tau,output,panel_rows,tau_stride=args
        key=(panel.device,int(panel.shape[0])); gram=self.scratch.get(key)
        if gram is None:
            gram=torch.empty((panel.shape[0],32,32),device=panel.device,dtype=torch.float32);self.scratch[key]=gram
        gram32_kernel[(panel.shape[0],)](panel,gram,panel_rows,int(panel.stride(0)),precision=self.precision,BLOCK_K=64,num_warps=4,num_stages=3)
        sub._t32_kernel().launch((panel.shape[0],1,1),(512,1,1),(gram,tau,output,tau_stride),shared_mem=(32*32*2+16*16)*4)


LAUNCHERS={name:Launcher(name) for name in ("tf32","tf32x3")}


@contextmanager
def patched(name):
    sub._e834_entry_sharded_gram_t32_kernel=ORIGINAL if name is None else lambda:LAUNCHERS[name]
    try: yield
    finally: sub._e834_entry_sharded_gram_t32_kernel=ORIGINAL


@torch.no_grad()
def run(data,name):
    with patched(name): return sub.custom_kernel(data)


def make_data(rotation=None):
    batch,n,cond,declared,case=SPEC
    if rotation is not None: declared=_combine(declared,rotation)
    return generate_input(batch,n,cond,benchmark_input_seed(declared),case)


def elapsed(fn):
    clear_l2_cache();begin,end=torch.cuda.Event(True),torch.cuda.Event(True)
    begin.record();output=fn();end.record();end.synchronize();value=float(begin.elapsed_time(end));del output;return value


def paired(data,name,pairs=32):
    functions={"production":lambda:run(data,None),name:lambda:run(data,name)}
    for fn in functions.values():fn()
    torch.cuda.synchronize();samples={key:[] for key in functions};savings=[]
    for index in range(pairs):
        order=tuple(functions) if index%2==0 else tuple(reversed(functions));row={}
        for key in order:row[key]=elapsed(functions[key]);samples[key].append(row[key])
        savings.append(row["production"]-row[name])
    return {"medians_ms":{key:statistics.median(values) for key,values in samples.items()},
            "paired_saving_median_ms":statistics.median(savings),"wins":sum(value>0 for value in savings),"pairs":pairs}


def main():
    digest=hashlib.sha256((ROOT/"submission.py").read_bytes()).hexdigest()
    if digest!=EXPECTED:raise RuntimeError(digest)
    data=make_data();base=run(data,None);result={"experiment":"E1615 tensor Gram/T32","submission_sha256":digest,"variants":{}}
    selected=None
    for name in LAUNCHERS:
        output=run(data,name);checker=list(check_implementation(data,output));timing=paired(data,name) if checker[0] else None
        row={"checker":checker,"vectors_max_abs":float((base[0]-output[0]).abs().amax()),
             "values_max_abs":float((base[1]-output[1]).abs().amax()),"timing":timing}
        result["variants"][name]=row;print(name,row,flush=True)
        if timing and timing["paired_saving_median_ms"]>=0.15 and (selected is None or timing["paired_saving_median_ms"]>result["variants"][selected]["timing"]["paired_saving_median_ms"]):selected=name
        del output
    result["selected"]=selected;result["rotations"]=[]
    if selected:
        for rotation in ROTATIONS:
            local=make_data(rotation);output=run(local,selected);row={"rotation":rotation,"checker":list(check_implementation(local,output))}
            result["rotations"].append(row);print("rotation",row,flush=True);del local,output
    result["decision"]="PROMOTE" if selected and len(result["rotations"])==len(ROTATIONS) and all(row["checker"][0] for row in result["rotations"]) else "NO_GO"
    result["submission_modified"]=False;OUTPUT.write_text(json.dumps(result,indent=2)+"\n")


if __name__=="__main__":main()
