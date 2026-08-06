"""E834: reuse the E832 cluster4 panel Gram in mixed512 exact routes."""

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
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
EXPECTED_HASH = "2cc4eb3d415d58d77dc9f2e1996c657a255e6f2cebc3cb0589217ae48b09f159"
OUTPUT = ROOT / "results/e834_mixed512_cluster4_gram_parent.json"
ORIGINAL = sub.dense_to_band32


def source_hash(): return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def matrix_for(rotation=None):
    declared = 770001 if rotation is None else _combine(770001, rotation)
    return generate_input(640, 512, 2, benchmark_input_seed(declared), "mixed")


def clustered_dense_to_band(matrix, **kwargs):
    kwargs["cluster_gram"] = True
    return ORIGINAL(matrix, **kwargs)


@contextlib.contextmanager
def patched(candidate):
    sub.dense_to_band32 = clustered_dense_to_band if candidate else ORIGINAL
    try: yield
    finally: sub.dense_to_band32 = ORIGINAL


@torch.no_grad()
def parent(matrix, candidate):
    with patched(candidate): return sub.custom_kernel(matrix)


def elapsed(function):
    clear_l2_cache(); a,b=torch.cuda.Event(True),torch.cuda.Event(True)
    a.record(); output=function(); b.record(); b.synchronize(); value=float(a.elapsed_time(b)); del output
    return value


def paired(old,new,pairs=12):
    for _ in range(16): old();new()
    oa=[];nb=[];ss=[];raw=[]
    for i in range(pairs):
        values=[elapsed(old),elapsed(new),elapsed(new),elapsed(old)]
        x=.5*(values[0]+values[3]);y=.5*(values[1]+values[2]);oa.append(x);nb.append(y);ss.append(x-y);raw.append(values)
        print(i,values,ss[-1],flush=True)
    return {"old_median_ms":statistics.median(oa),"new_median_ms":statistics.median(nb),
            "paired_saving_median_ms":statistics.median(ss),"new_wins":sum(x>0 for x in ss),
            "abba_raw_ms":raw,"paired_savings_ms":ss}


@torch.no_grad()
def main():
    if source_hash()!=EXPECTED_HASH: raise RuntimeError(source_hash())
    if int(torch.cuda.current_stream().cuda_stream)!=int(torch.cuda.default_stream().cuda_stream): raise RuntimeError("default stream required")
    matrix=matrix_for();checker=list(check_implementation(matrix,parent(matrix,True)));timing=None;rotations=[]
    if checker[0]: timing=paired(lambda:parent(matrix,False),lambda:parent(matrix,True))
    if timing and timing["paired_saving_median_ms"]>=0.5:
        for rotation in (17,5907,99173,20260703,271828,314159):
            local=matrix_for(rotation);c=list(check_implementation(local,parent(local,True)));rotations.append({"rotation":rotation,"checker":c});print(rotations[-1],flush=True)
            if not c[0]:break
    result={"experiment":"E834 mixed512 cluster4 Gram parent","submission_sha256":EXPECTED_HASH,
            "checker":checker,"parent_timing":timing,"rotations":rotations,
            "submission_sha256_at_finish":source_hash(),"submission_modified":False}
    OUTPUT.write_text(json.dumps(result,indent=2)+"\n");print(json.dumps(result,indent=2),flush=True)


if __name__=="__main__":main()
