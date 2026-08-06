"""E929: n48 Householder/tridiagonal megakernel for E927 boundary RR."""

from __future__ import annotations

from contextlib import contextmanager
from eval import _combine
import functools
import hashlib
import json
from pathlib import Path
import statistics
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research import e927_rankdef_boundary_rayleigh as boundary
from utils import clear_l2_cache


EXPECTED_HASH = "801985b830d3e693b26d9b1bfe4d12c0a806353e3dec0d87b909b26aa3839f44"
OUTPUT = ROOT / "results/e929_rankdef_local48_megakernel_801985b8.json"
NAME = "e929_tridiagonal48_tensor_wy"
ORIGINAL_EIGH = torch.linalg.eigh
ROTATIONS = (None, 17, 5907, 99173, 20260703, 314159, 675891)


def source():
    text = sub._paired_packed_update_source(
        sub._N96_PACKED_TILED_SOURCE, wide=False
    ).replace("step < 27", "step < 24")
    wy_begin = text.index(
        "  // Apply normalized reflectors in reverse blocks of WY_BLOCK."
    )
    direct_store = '''  // Sturm bisection emits ascending columns.
  for (int index = tid; index < N * N; index += blockDim.x) {
    const int row = index / N;
    const int column = index - row * N;
    output_q[(matrix_id * N + row) * N + column] = q[row * N + column];
  }
  if (tid == 0) timers[matrix_id * 5 + 4] = clock64();
}
'''
    text = text[:wy_begin] + direct_store
    return (
        text.replace("constexpr int N = 96;", "constexpr int N = 48;")
        .replace("constexpr int HALF = 96;", "constexpr int HALF = 48;")
        .replace("tridiagonal96_packed_tiled_singlecta", NAME)
    )


@functools.cache
def kernel():
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source(), NAME), NAME)


@torch.no_grad()
def local48(data):
    batch = data.shape[0]
    vectors = torch.empty_like(data)
    values = torch.empty(data.shape[:-1], device=data.device)
    saved = torch.empty_like(data)
    timers = torch.empty((batch, 5), device=data.device, dtype=torch.int64)
    kernel().launch(
        (batch, 1, 1), (256, 1, 1),
        (data, vectors, values, saved, timers, 2.0e-7),
        shared_mem=sub._N96_SHARED_BYTES,
    )
    return sub._tensor_wy_backtransform_saved_(vectors, saved), values


def matrix_for(rotation=None):
    declared=770003 if rotation is None else _combine(770003,rotation)
    return generate_input(640,512,0,benchmark_input_seed(declared),"rankdef")


@torch.no_grad()
def capture_local(data):
    captured=[]
    def wrapper(matrix,*args,**kwargs):
        if matrix.ndim==3 and matrix.shape[-2:]==(48,48): captured.append(matrix.detach().clone())
        return ORIGINAL_EIGH(matrix,*args,**kwargs)
    torch.linalg.eigh=wrapper
    try:
        with boundary.patched(24): output=sub.custom_kernel(data)
        del output;torch.cuda.synchronize()
    finally:torch.linalg.eigh=ORIGINAL_EIGH
    if len(captured)!=1:raise RuntimeError(f"expected one local48 wave, got {len(captured)}")
    return captured[0]


@contextmanager
def patched_parent(candidate):
    if not candidate:
        yield
        return
    def wrapper(matrix,*args,**kwargs):
        if matrix.ndim==3 and matrix.shape[-2:]==(48,48):
            vectors,values=local48(matrix)
            return values,vectors
        return ORIGINAL_EIGH(matrix,*args,**kwargs)
    torch.linalg.eigh=wrapper
    try:
        with boundary.patched(24): yield
    finally:torch.linalg.eigh=ORIGINAL_EIGH


@torch.no_grad()
def parent(data,candidate):
    with patched_parent(candidate):return sub.custom_kernel(data)


@torch.no_grad()
def evaluate(data,candidate):
    calls=[]
    outer=torch.linalg.eigh
    def audit(matrix,*args,**kwargs):
        if matrix.ndim==3 and matrix.shape[-2:]==(512,512):calls.append(int(matrix.shape[0]))
        return outer(matrix,*args,**kwargs)
    # For the candidate the local wrapper is installed inside parent; audit
    # the production arm directly and candidate fallback through delegation.
    if not candidate:torch.linalg.eigh=audit
    try:
        output=parent(data,candidate);torch.cuda.synchronize()
    finally:torch.linalg.eigh=ORIGINAL_EIGH
    return {"checker":list(check_implementation(data,output)),"finite":bool(torch.isfinite(output[0]).all() and torch.isfinite(output[1]).all()),"exact_batches":calls}


def elapsed(fn):
    clear_l2_cache();begin=torch.cuda.Event(True);end=torch.cuda.Event(True)
    begin.record();output=fn();end.record();end.synchronize();value=float(begin.elapsed_time(end));del output;return value


def paired(old,new,pairs=24):
    old();new();new();old();torch.cuda.synchronize();a=[];b=[];d=[]
    for index in range(pairs):
        order=((False,old),(True,new))
        if index&1:order=tuple(reversed(order))
        row={label:elapsed(fn) for label,fn in order};a.append(row[False]);b.append(row[True]);d.append(row[False]-row[True])
    return {"baseline_median_ms":statistics.median(a),"candidate_median_ms":statistics.median(b),"paired_saving_median_ms":statistics.median(d),"wins":sum(x>0 for x in d),"pairs":pairs,"baseline_samples_ms":a,"candidate_samples_ms":b,"paired_savings_ms":d}


def main():
    digest=hashlib.sha256((ROOT/"submission.py").read_bytes()).hexdigest()
    if digest!=EXPECTED_HASH:raise RuntimeError(f"source drift: {digest}")
    actual=matrix_for();local=capture_local(actual)
    local_output=local48(local);torch.cuda.synchronize()
    local_check=list(check_implementation(local,local_output))
    local_timing=paired(lambda:ORIGINAL_EIGH(local),lambda:local48(local),pairs=20)
    result={"experiment":"E929 rankdef boundary local48 megakernel","submission_sha256":digest,"local_shape":list(local.shape),"local_checker":local_check,"local_timing":local_timing,"rows":[]}
    print('local',local_check,local_timing,flush=True)
    if local_check[0]:
        safe=True
        for rotation in ROTATIONS:
            data=actual if rotation is None else matrix_for(rotation)
            old=evaluate(data,False);new=evaluate(data,True)
            passed=bool(new["checker"][0] and new["finite"])
            result["rows"].append({"rotation":rotation,"passed":passed,"baseline":old,"candidate":new})
            safe&=passed;print(rotation,passed,old,new,flush=True)
            if not passed:break
        result["safe"]=safe
        result["parent_timing"]=paired(lambda:parent(actual,False),lambda:parent(actual,True)) if safe else None
    OUTPUT.write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result,indent=2),flush=True)


if __name__=="__main__":main()
