"""Geometric1024 active352 completion: FP16 replay before retained Newton."""

from __future__ import annotations

import contextlib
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
EXPECTED_HASH="344b744cd16ec620e1b46703066e0f911f00780e00a359e1570427872a480b27"
ORIGINAL=sub._active352_completion
ROTATIONS=(None,17,5907,99173,20260703)


def source_hash():return hashlib.sha256((ROOT/"submission.py").read_bytes()).hexdigest()


def build_candidate():
    source=inspect.getsource(ORIGINAL).replace(
        "def _active352_completion(","def e712_active352_half_replay(",1)
    old='''        result = _e392_batched_identity1024(batch, matrix.device)
        first_replay = True
        for offset, reflector, triangular in reversed(
            ((0, first[0], first[1]), (192, second_v, second_t))
        ):
            active = result[:, offset:, offset:] if offset else result
            projection = (
                reflector.mT if first_replay else reflector.mT @ active
            )
            active -= reflector @ (triangular.mT @ projection)
            first_replay = False

        # Preserve the production geometric completion's single high-precision
'''
    new='''        result = _e392_batched_identity1024(batch, matrix.device).half()
        first_replay = True
        for offset, reflector, triangular in reversed(
            ((0, first[0], first[1]), (192, second_v, second_t))
        ):
            active = result[:, offset:, offset:] if offset else result
            reflector16 = reflector.half()
            triangular16 = triangular.half()
            projection = (
                reflector16.mT if first_replay else reflector16.mT @ active
            )
            active -= reflector16 @ (triangular16.mT @ projection)
            first_replay = False
        result = result.float()

        # Preserve the production geometric completion's single high-precision
'''
    if source.count(old)!=1:raise RuntimeError("active352 replay anchor changed")
    namespace=dict(sub.__dict__);exec(compile(source.replace(old,new,1),__file__,"exec"),namespace)
    return namespace["e712_active352_half_replay"]


CANDIDATE=build_candidate()


@contextlib.contextmanager
def patched(candidate):
    sub._active352_completion=CANDIDATE if candidate else ORIGINAL
    try:yield
    finally:sub._active352_completion=ORIGINAL


def matrix_for(rotation=None):
    declared=780007 if rotation is None else _combine(780007,rotation)
    return generate_input(60,1024,0,benchmark_input_seed(declared),
                          "lapack_dense_geometric_spectrum")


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
    result={"experiment":"E712 geometric1024 FP16 completion replay","source_hash":source_hash(),
            "checks":checks,"parent32":timing,"decision":"PROMOTE" if timing and
            timing["saving_median_ms"]>=0.2 and timing["wins"]>=24 else "NO_GO"}
    print(json.dumps(result,indent=2),flush=True)
    (ROOT/"results/e712_geometric_half_completion_replay.json").write_text(json.dumps(result,indent=2)+"\n")


if __name__=="__main__":main()
