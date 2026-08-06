"""BW465: reuse E483's bit-exact half projector across mixed512 branches.

The spectrum n512 route and lowrank positive n384/n192 splits still materialize
``0.5 * (eye - sign.float())`` through eager cast/subtract/scale kernels.  This
research-only adapter routes all three expressions through the already proven
generic E483 half-sign projector kernel.  Sign iterations, CQR checkpoints,
and every matrix-product association remain unchanged.
"""

from __future__ import annotations

import argparse
import contextlib
import inspect
import json
import statistics
from pathlib import Path
from typing import Any, Iterator

import torch

import submission as sub
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


ROOT=Path(__file__).resolve().parents[1]
SPEC=("mixed512",640,512,2,770001,"mixed")
ROTATION_GLOBAL_SEEDS=(1,5907,99173,20260703)
ORIGINALS={
    "spectrum":sub._e484_mixed_spectrum_pre,
    "lowrank_root":sub._e212_mixed_lowrank_root_split,
    "lowrank_child":sub._e212_mixed_lowrank_child_split,
}


def compile_variant(original,new_name,old,new,extras):
    source=inspect.getsource(original).replace(
        f"def {original.__name__}(",f"def {new_name}(",1)
    if source.count(old)!=1:raise RuntimeError(f"{original.__name__} template changed")
    source=source.replace(old,new,1);namespace=dict(sub.__dict__);namespace.update(extras)
    exec(source,namespace);return namespace[new_name]


FUSED={
    "spectrum":compile_variant(ORIGINALS["spectrum"],"_bw465_spectrum",
        "projector = 0.5 * (eye - sign.to(torch.float32))",
        "projector = _e483_half_sign_projector(sign)",{}),
    "lowrank_root":compile_variant(ORIGINALS["lowrank_root"],"_bw465_lowrank_root",
        "projector = 0.5 * (eye - sign.float())",
        "projector = _e483_half_sign_projector(sign)",{}),
    "lowrank_child":compile_variant(ORIGINALS["lowrank_child"],"_bw465_lowrank_child",
        "operator = 0.5 * (eye - sign.float())",
        "operator = _e483_half_sign_projector(sign)",{}),
}


CAPTURED:list[tuple[str,torch.Tensor]]=[]
def _capture(label,sign,eye):
    CAPTURED.append((label,sign.clone()));return 0.5*(eye-sign.to(torch.float32))


CAPTURES={
    "spectrum":compile_variant(ORIGINALS["spectrum"],"_bw465_capture_spectrum",
        "projector = 0.5 * (eye - sign.to(torch.float32))",
        "projector = _bw465_capture('spectrum', sign, eye)",{"_bw465_capture":_capture}),
    "lowrank_root":compile_variant(ORIGINALS["lowrank_root"],"_bw465_capture_root",
        "projector = 0.5 * (eye - sign.float())",
        "projector = _bw465_capture('lowrank_root', sign, eye)",{"_bw465_capture":_capture}),
    "lowrank_child":compile_variant(ORIGINALS["lowrank_child"],"_bw465_capture_child",
        "operator = 0.5 * (eye - sign.float())",
        "operator = _bw465_capture('lowrank_child', sign, eye)",{"_bw465_capture":_capture}),
}


@contextlib.contextmanager
def patched(functions)->Iterator[None]:
    names={"spectrum":"_e484_mixed_spectrum_pre","lowrank_root":"_e212_mixed_lowrank_root_split",
        "lowrank_child":"_e212_mixed_lowrank_child_split"}
    saved={key:getattr(sub,name) for key,name in names.items()}
    for key,name in names.items():setattr(sub,name,functions[key])
    try:yield
    finally:
        for key,name in names.items():setattr(sub,name,saved[key])


def matrix_for(declared_seed:int=SPEC[4]):
    _,batch,n,cond,_,case=SPEC
    return generate_input(batch,n,cond,benchmark_input_seed(declared_seed),case)


@torch.no_grad()
def parent_call(matrix,candidate):
    if not candidate:return sub.custom_kernel(matrix)
    with patched(FUSED):return sub.custom_kernel(matrix)


def elapsed(function):
    clear_l2_cache();a=torch.cuda.Event(True);b=torch.cuda.Event(True);a.record();out=function();b.record();b.synchronize()
    value=a.elapsed_time(b);del out;return value


@torch.no_grad()
def paired(baseline,candidate,pairs):
    for fn in (baseline,candidate,candidate,baseline):o=fn();del o
    torch.cuda.synchronize();samples={"production":[],"candidate":[]};deltas=[]
    for pair in range(pairs):
        order=(("production",baseline),("candidate",candidate))
        if pair%2:order=tuple(reversed(order))
        local={}
        for name,fn in order:value=elapsed(fn);samples[name].append(value);local[name]=value
        deltas.append(local["candidate"]-local["production"])
    p=statistics.median(samples["production"]);c=statistics.median(samples["candidate"])
    return {"production_median_ms":p,"candidate_median_ms":c,"speedup":p/c,
        "reduction_percent":100*(1-c/p),"median_paired_delta_ms":statistics.median(deltas),
        "faster_pairs":sum(x<0 for x in deltas),"samples_ms":samples,"cold_l2_each_call":True}


@torch.no_grad()
def stage_group(entries,candidate):
    outputs=[]
    for _,sign in entries:
        if candidate:outputs.append(sub._e483_half_sign_projector(sign))
        else:
            eye=torch.eye(sign.shape[-1],device=sign.device).expand(sign.shape[0],-1,-1)
            outputs.append(0.5*(eye-sign.to(torch.float32)))
    return outputs


@torch.no_grad()
def check_parent(matrix):
    try:
        output=parent_call(matrix,True);good,message=check_implementation(matrix,output)
        return {"passed":bool(good),"message":message,"error":None}
    except Exception as error:return {"passed":False,"message":"candidate raised","error":repr(error)}


@torch.no_grad()
def evaluate(stage_pairs,parent_pairs):
    current=int(torch.cuda.current_stream().cuda_stream);default=int(torch.cuda.default_stream().cuda_stream)
    if current!=default:raise RuntimeError("BW465 requires default stream")
    matrix=matrix_for();CAPTURED.clear()
    with patched(CAPTURES):sub.custom_kernel(matrix)
    torch.cuda.synchronize();entries=list(CAPTURED);individual=[]
    for label,sign in entries:
        eye=torch.eye(sign.shape[-1],device=sign.device).expand(sign.shape[0],-1,-1)
        production=0.5*(eye-sign.to(torch.float32));candidate=sub._e483_half_sign_projector(sign)
        torch.cuda.synchronize();individual.append({"label":label,"shape":list(sign.shape),
            "max_abs_diff":float((candidate-production).abs().amax().item()),
            "timing":paired(lambda sign=sign,eye=eye:0.5*(eye-sign.to(torch.float32)),
                lambda sign=sign:sub._e483_half_sign_projector(sign),stage_pairs)})
    group=paired(lambda:stage_group(entries,False),lambda:stage_group(entries,True),stage_pairs)
    result={"device":torch.cuda.get_device_name(),"stream":{"current":current,"default":default},
        "candidate":"generic_e483_half_projector_mixed512","captured_calls":len(entries),
        "individual":individual,"group":group,"parent":None,"rotations":None,"submission_modified":False}
    print("stages",individual,"group",group,flush=True)
    if group["production_median_ms"]<0.2 or group["speedup"]<1.005:
        result["decision"]="close: cumulative stage below 0.2ms or 0.5%";return result
    parent={"checker":check_parent(matrix),"timing":paired(lambda:parent_call(matrix,False),
        lambda:parent_call(matrix,True),parent_pairs)};result["parent"]=parent
    print("parent",parent,flush=True);rotations=[]
    for global_seed in ROTATION_GLOBAL_SEEDS:
        declared=_combine(SPEC[4],global_seed);local=matrix_for(declared);checked=check_parent(local)
        rotations.append({"global_seed":global_seed,"declared_seed":declared,
            "actual_seed":benchmark_input_seed(declared),"checker":checked})
        print("rotation",global_seed,checked["passed"],flush=True)
    result["rotations"]=rotations;checks=parent["checker"]["passed"] and all(x["checker"]["passed"] for x in rotations)
    result["decision"]=("promote for integration audit" if checks and parent["timing"]["speedup"]>=1.005
        else "close: correctness or parent half-percent gate failed");return result


def main():
    parser=argparse.ArgumentParser();parser.add_argument("--stage-pairs",type=int,default=21)
    parser.add_argument("--parent-pairs",type=int,default=40);parser.add_argument("--output",type=Path,
        default=ROOT/"results"/"bw465_mixed512_half_projectors.json");args=parser.parse_args()
    if args.parent_pairs<40:raise ValueError("need 40 parent pairs")
    result=evaluate(args.stage_pairs,args.parent_pairs);args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({"decision":result["decision"],"individual":result["individual"],
        "group":result["group"],"parent":result["parent"]},indent=2))


if __name__=="__main__":main()
