"""E826: independent named barriers for E549's four quad subgroups.

Production's safe-quad schedule lets four eight-warp subgroups update four
disjoint spatial blocks, but every local phase still uses a whole-CTA
``__syncthreads``.  This candidate uses barrier IDs 1--4 with an expected
arrival count of 256 whenever the quad wave is active; the short tail keeps
the original CTA barrier.  Reflector-chain and column-final cluster barriers
are unchanged.  submission.py is patched only in process.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
from pathlib import Path
import statistics

import torch

import submission as sub
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research import b200_band32_safe_quad as quad
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
EXPECTED_HASH = "504cd8ce463dc221440f521fd96da83f05715e42c236615fe0e5512248796841"
OUTPUT = ROOT / "results/e826_e549_quad_named_barriers.json"
NAME = "e826_e549_quad_named_barriers"
ORIGINAL = sub._e549_band32_to_tridiagonal_n1024


def source_hash():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def candidate_source():
    source = quad.safe_source(NAME, quad=True)
    header = (
        "        for (int block_wave = rank; block_wave < block_count; "
        "block_wave += (block_wave + 13 < block_count ? 16 : 4)) {"
    )
    if source.count(header) != 1:
        raise RuntimeError("quad loop anchor changed")
    start = source.index(header)
    end = source.rindex("        cluster.sync();")
    segment = source[start:end]
    barriers = segment.count("__syncthreads();")
    if barriers != 7:
        raise RuntimeError(f"expected seven local barriers, got {barriers}")
    replacement = """if (quad) {
                asm volatile("bar.sync %0, 256;" :: "r"(subgroup + 1) : "memory");
            } else {
                __syncthreads();
            }"""
    segment = segment.replace("__syncthreads();", replacement)
    return source[:start] + segment + source[end:]


_KERNEL = None


def kernel():
    global _KERNEL
    if _KERNEL is None:
        _KERNEL = sub.CUDAKernel(sub._fast_nvrtc_compile(candidate_source(), NAME), NAME)
    return _KERNEL


@torch.no_grad()
def chase(matrix):
    output=matrix.clone()
    reflectors=torch.empty((matrix.shape[0],1024,32,64),device=matrix.device,dtype=torch.float32)
    kernel().launch((matrix.shape[0]*4,1,1),(1024,1,1),(output,reflectors))
    return output,reflectors


@contextlib.contextmanager
def patched(candidate):
    sub._e549_band32_to_tridiagonal_n1024=chase if candidate else ORIGINAL
    try: yield
    finally: sub._e549_band32_to_tridiagonal_n1024=ORIGINAL


def matrix_for(rotation=None):
    declared=770002 if rotation is None else _combine(770002,rotation)
    return generate_input(60,1024,2,benchmark_input_seed(declared),"mixed")


@torch.no_grad()
def parent(matrix,candidate):
    with patched(candidate): return sub.custom_kernel(matrix)


@torch.no_grad()
def common_band(matrix):
    exact=matrix[quad.exact_mask(matrix)].contiguous()
    return quad.common_band(exact)[0]


def elapsed(function):
    clear_l2_cache(); begin=torch.cuda.Event(True); end=torch.cuda.Event(True)
    begin.record(); output=function(); end.record(); end.synchronize()
    value=float(begin.elapsed_time(end)); del output; return value


def paired(old,new,pairs):
    old();new();new();old();a=[];b=[];s=[]
    for i in range(pairs):
        order=((False,old),(True,new)) if not i&1 else ((True,new),(False,old));row={}
        for label,fn in order:row[label]=elapsed(fn)
        a.append(row[False]);b.append(row[True]);s.append(row[False]-row[True])
    return {"old_median_ms":statistics.median(a),"new_median_ms":statistics.median(b),
            "paired_saving_median_ms":statistics.median(s),"new_wins":sum(x>0 for x in s),
            "old_samples_ms":a,"new_samples_ms":b,"paired_savings_ms":s}


@torch.no_grad()
def main():
    if source_hash()!=EXPECTED_HASH:raise RuntimeError(source_hash())
    if int(torch.cuda.current_stream().cuda_stream)!=int(torch.cuda.default_stream().cuda_stream):raise RuntimeError("default stream required")
    matrix=matrix_for();band=common_band(matrix);old=ORIGINAL(band);new=chase(band)
    equality={"tridiagonal_bitwise":bool(torch.equal(old[0],new[0])),
              "reflectors_bitwise":bool(torch.equal(old[1],new[1])),
              "tridiagonal_max_abs":float((old[0]-new[0]).abs().amax().item()),
              "reflectors_max_abs":float((old[1]-new[1]).abs().amax().item())}
    stage=paired(lambda:ORIGINAL(band),lambda:chase(band),24)
    checker=list(check_implementation(matrix,parent(matrix,True))) if equality["tridiagonal_bitwise"] and equality["reflectors_bitwise"] else [False,"stage not bitwise"]
    parent_timing=paired(lambda:parent(matrix,False),lambda:parent(matrix,True),24) if checker[0] and stage["paired_saving_median_ms"]>=0.2 else None
    rotations=[]
    if parent_timing is not None and parent_timing["paired_saving_median_ms"]>=0.2:
        for rotation in (17,5907,99173,20260703,271828,314159):
            local=matrix_for(rotation);local_checker=list(check_implementation(local,parent(local,True)))
            rotations.append({"rotation":rotation,"checker":local_checker});print(rotation,local_checker,flush=True)
            if not local_checker[0]:break
    result={"experiment":"E826 E549 quad named barriers","submission_sha256":EXPECTED_HASH,
            "equality":equality,"stage":stage,"checker":checker,"parent":parent_timing,
            "rotations":rotations,"submission_sha256_at_finish":source_hash(),"submission_modified":False}
    OUTPUT.write_text(json.dumps(result,indent=2)+"\n");print(json.dumps(result,indent=2),flush=True)


if __name__=="__main__":main()
