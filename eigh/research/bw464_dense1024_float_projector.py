"""BW464: bit-exact FP32 sign-to-projector fusion for dense1024 splits.

The generic dense1024 spectral splitter forms ``0.5 * (eye - sign)`` at both
the n1024 root and the two batched n512 children.  This research-only Triton
kernel synthesizes diagonal identity values and performs subtraction/scaling
in one pass.  Matrix-sign iterations, checkpoints, GEMMs, and all following
associations are unchanged.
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
import triton
import triton.language as tl

import submission as sub
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
SPEC = ("dense1024", 60, 1024, 2, 75342, "dense")
ROTATION_GLOBAL_SEEDS = (1, 5907, 99173, 20260703)
ORIGINAL_SPLIT = sub.spectral_split_fast_cholesky


@triton.jit
def _float_sign_projector_kernel(sign, output, total, n: tl.constexpr, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < total
    element = offsets % (n * n)
    row = element // n
    column = element - row * n
    value = tl.load(sign + offsets, mask=mask, other=0.0)
    identity = (row == column).to(tl.float32)
    tl.store(output + offsets, 0.5 * (identity - value), mask=mask)


@torch.no_grad()
def fused_projector(sign: torch.Tensor) -> torch.Tensor:
    output = torch.empty_like(sign)
    total = output.numel()
    _float_sign_projector_kernel[(triton.cdiv(total, 4096),)](
        sign, output, total, n=sign.shape[-1], BLOCK=4096,
        num_warps=8, num_stages=1,
    )
    return output


def compile_variant(new_name: str, replacement: str, extras: dict):
    source = inspect.getsource(ORIGINAL_SPLIT)
    source = source.replace(
        f"def {ORIGINAL_SPLIT.__name__}(", f"def {new_name}(", 1
    )
    old = "low_projector = 0.5 * (eye - sign)"
    if source.count(old) != 1:
        raise RuntimeError("generic projector template changed")
    source = source.replace(old, replacement, 1)
    namespace = dict(sub.__dict__); namespace.update(extras)
    exec(source, namespace)
    return namespace[new_name]


FUSED_SPLIT = compile_variant(
    "_bw464_fused_split",
    "low_projector = _bw464_fused_projector(sign)",
    {"_bw464_fused_projector": fused_projector},
)


_CAPTURED_SIGNS: list[torch.Tensor] = []


def _capture_hook(sign: torch.Tensor, eye: torch.Tensor):
    _CAPTURED_SIGNS.append(sign.clone())
    return 0.5 * (eye - sign)


CAPTURE_SPLIT = compile_variant(
    "_bw464_capture_split",
    "low_projector = _bw464_capture_hook(sign, eye)",
    {"_bw464_capture_hook": _capture_hook},
)


@contextlib.contextmanager
def patched(function) -> Iterator[None]:
    original = sub.spectral_split_fast_cholesky
    sub.spectral_split_fast_cholesky = function
    try:
        yield
    finally:
        sub.spectral_split_fast_cholesky = original


def matrix_for(declared_seed: int = SPEC[4]):
    _, batch, n, cond, _, case = SPEC
    return generate_input(batch, n, cond, benchmark_input_seed(declared_seed), case)


@torch.no_grad()
def parent_call(matrix: torch.Tensor, candidate: bool):
    if not candidate: return sub.custom_kernel(matrix)
    with patched(FUSED_SPLIT): return sub.custom_kernel(matrix)


def elapsed(function) -> float:
    clear_l2_cache(); begin=torch.cuda.Event(True); end=torch.cuda.Event(True)
    begin.record(); output=function(); end.record(); end.synchronize()
    duration=begin.elapsed_time(end); del output; return duration


@torch.no_grad()
def paired(baseline, candidate, pairs: int) -> dict[str, Any]:
    for function in (baseline,candidate,candidate,baseline):
        output=function(); del output
    torch.cuda.synchronize(); samples={"production":[],"candidate":[]}; deltas=[]
    for pair in range(pairs):
        order=(("production",baseline),("candidate",candidate))
        if pair%2: order=tuple(reversed(order))
        local={}
        for name,function in order:
            sample=elapsed(function);samples[name].append(sample);local[name]=sample
        deltas.append(local["candidate"]-local["production"])
    production=statistics.median(samples["production"])
    candidate_time=statistics.median(samples["candidate"])
    return {"production_median_ms":production,"candidate_median_ms":candidate_time,
        "speedup":production/candidate_time,
        "reduction_percent":100.0*(1.0-candidate_time/production),
        "median_paired_delta_ms":statistics.median(deltas),
        "faster_pairs":sum(delta<0 for delta in deltas),"samples_ms":samples,
        "cold_l2_each_call":True}


@torch.no_grad()
def projector_group(signs: list[torch.Tensor], candidate: bool):
    outputs=[]
    for sign in signs:
        if candidate: outputs.append(fused_projector(sign))
        else:
            eye=torch.eye(sign.shape[-1],device=sign.device).expand(sign.shape[0],-1,-1)
            outputs.append(0.5*(eye-sign))
    return outputs


@torch.no_grad()
def check_parent(matrix: torch.Tensor) -> dict[str, Any]:
    try:
        output=parent_call(matrix,True);good,message=check_implementation(matrix,output)
        return {"passed":bool(good),"message":message,"error":None}
    except Exception as error:
        return {"passed":False,"message":"candidate raised","error":repr(error)}


@torch.no_grad()
def evaluate(stage_pairs:int,parent_pairs:int)->dict[str,Any]:
    current=int(torch.cuda.current_stream().cuda_stream);default=int(torch.cuda.default_stream().cuda_stream)
    if current!=default:raise RuntimeError("BW464 requires default stream")
    matrix=matrix_for();_CAPTURED_SIGNS.clear()
    with patched(CAPTURE_SPLIT): sub.custom_kernel(matrix)
    torch.cuda.synchronize();signs=list(_CAPTURED_SIGNS)
    individual=[]
    for sign in signs:
        eye=torch.eye(sign.shape[-1],device=sign.device).expand(sign.shape[0],-1,-1)
        production=0.5*(eye-sign);candidate=fused_projector(sign);torch.cuda.synchronize()
        individual.append({"shape":list(sign.shape),
            "max_abs_diff":float((candidate-production).abs().amax().item()),
            "timing":paired(lambda sign=sign,eye=eye:0.5*(eye-sign),
                lambda sign=sign:fused_projector(sign),stage_pairs)})
    group=paired(lambda:projector_group(signs,False),lambda:projector_group(signs,True),stage_pairs)
    result:dict[str,Any]={"device":torch.cuda.get_device_name(),
        "stream":{"current":current,"default":default},
        "candidate":"dense1024_fp32_sign_projector_fusion",
        "captured_calls":len(signs),"individual_stages":individual,
        "group_stage":group,"parent":None,"rotations":None,"submission_modified":False}
    print("stages",individual,"group",group,flush=True)
    if group["production_median_ms"]<0.2 or group["speedup"]<1.005:
        result["decision"]="close: stage below 0.2ms or 0.5% gate"
        return result
    parent={"checker":check_parent(matrix),"timing":paired(
        lambda:parent_call(matrix,False),lambda:parent_call(matrix,True),parent_pairs)}
    result["parent"]=parent;print("parent",parent,flush=True)
    rotations=[]
    for global_seed in ROTATION_GLOBAL_SEEDS:
        declared=_combine(SPEC[4],global_seed);local=matrix_for(declared);checked=check_parent(local)
        rotations.append({"global_seed":global_seed,"declared_seed":declared,
            "actual_seed":benchmark_input_seed(declared),"checker":checked})
        print("rotation",global_seed,checked["passed"],flush=True)
    result["rotations"]=rotations
    checks=parent["checker"]["passed"] and all(r["checker"]["passed"] for r in rotations)
    result["decision"]=("promote for integration audit" if checks and
        parent["timing"]["speedup"]>=1.005 else
        "close: correctness or half-percent parent gate failed")
    return result


def main()->None:
    parser=argparse.ArgumentParser();parser.add_argument("--stage-pairs",type=int,default=21)
    parser.add_argument("--parent-pairs",type=int,default=25)
    parser.add_argument("--output",type=Path,default=ROOT/"results"/"bw464_dense1024_float_projector.json")
    args=parser.parse_args()
    if args.parent_pairs<20:raise ValueError("need 20+ parent pairs")
    result=evaluate(args.stage_pairs,args.parent_pairs);args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({"decision":result["decision"],"stages":result["individual_stages"],
        "group":result["group_stage"],"parent":result["parent"]},indent=2))


if __name__=="__main__":main()
