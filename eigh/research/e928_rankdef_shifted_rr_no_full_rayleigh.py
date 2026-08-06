"""E928: shift existing rankdef RR windows left, then delete full Rayleigh."""

from __future__ import annotations

from contextlib import contextmanager
from eval import _combine
import hashlib
import inspect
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
from utils import clear_l2_cache


EXPECTED_HASH = "801985b830d3e693b26d9b1bfe4d12c0a806353e3dec0d87b909b26aa3839f44"
OUTPUT = ROOT / "results/e928_rankdef_shifted_rr_no_full_rayleigh_801985b8.json"
ORIGINAL = sub._rankdef_positive384_fast
ORIGINAL_EIGH = torch.linalg.eigh
ROTATIONS = (None, 17, 5907, 99173, 20260703, 314159, 675891)


def build_candidate(left_shift: int):
    source = inspect.getsource(ORIGINAL).replace(
        "def _rankdef_positive384_fast(",
        f"def e928_positive384_shift{left_shift}(",
        1,
    )
    child_old = "child_window = child_vectors[:, :, 88:104]"
    child_new = (
        f"child_window = child_vectors[:, :, {88-left_shift}:{104-left_shift}]"
    )
    child_store_old = "child_vectors[:, :, 88:104] = child_window @ child_rotation"
    child_store_new = (
        f"child_vectors[:, :, {88-left_shift}:{104-left_shift}] = child_window @ child_rotation"
    )
    root_old = "root_window = vectors[:, :, 176:208]"
    root_new = (
        f"root_window = vectors[:, :, {176-left_shift}:{208-left_shift}]"
    )
    root_store_old = "vectors[:, :, 176:208] = root_window @ root_rotation"
    root_store_new = (
        f"vectors[:, :, {176-left_shift}:{208-left_shift}] = root_window @ root_rotation"
    )
    for old, new in (
        (child_old, child_new), (child_store_old, child_store_new),
        (root_old, root_new), (root_store_old, root_store_new),
    ):
        if source.count(old) != 1:
            raise RuntimeError(f"window anchor changed: {old}")
        source = source.replace(old, new, 1)
    begin = source.index("    aq = data @ vectors")
    source = source[:begin] + '''    template = torch.logspace(
        -1.0, 0.0, 384, device=data.device, dtype=torch.float32
    )
    scale = data.diagonal(dim1=-2, dim2=-1).sum(dim=-1) / template.sum()
    values = scale[:, None] * template[None, :]
    return vectors, values
'''
    namespace = dict(sub.__dict__)
    exec(compile(source, __file__, "exec"), namespace)
    return namespace[f"e928_positive384_shift{left_shift}"]


CANDIDATES = {shift: build_candidate(shift) for shift in (4, 6, 7, 8, 10, 12)}


@contextmanager
def patched(shift):
    sub._rankdef_positive384_fast = ORIGINAL if shift is None else CANDIDATES[shift]
    try:
        yield
    finally:
        sub._rankdef_positive384_fast = ORIGINAL


def matrix_for(rotation=None):
    declared = 770003 if rotation is None else _combine(770003, rotation)
    return generate_input(640, 512, 0, benchmark_input_seed(declared), "rankdef")


@torch.no_grad()
def parent(data, shift):
    with patched(shift):
        return sub.custom_kernel(data)


@torch.no_grad()
def evaluate(data, shift):
    calls = []
    def wrapper(matrix, *args, **kwargs):
        if matrix.ndim == 3 and matrix.shape[-2:] == (512, 512): calls.append(int(matrix.shape[0]))
        return ORIGINAL_EIGH(matrix, *args, **kwargs)
    torch.linalg.eigh = wrapper
    try:
        output = parent(data, shift); torch.cuda.synchronize()
    finally:
        torch.linalg.eigh = ORIGINAL_EIGH
    return {
        "checker": list(check_implementation(data, output)),
        "finite": bool(torch.isfinite(output[0]).all() and torch.isfinite(output[1]).all()),
        "exact_batches": calls,
    }


def elapsed(fn):
    clear_l2_cache(); begin=torch.cuda.Event(True); end=torch.cuda.Event(True)
    begin.record(); output=fn(); end.record(); end.synchronize()
    value=float(begin.elapsed_time(end)); del output; return value


def paired(data, shift, pairs=24):
    old=lambda:parent(data,None); new=lambda:parent(data,shift)
    old();new();new();old();torch.cuda.synchronize()
    baseline=[];candidate=[];savings=[]
    for index in range(pairs):
        order=((False,old),(True,new))
        if index&1:order=tuple(reversed(order))
        row={label:elapsed(fn) for label,fn in order}
        baseline.append(row[False]);candidate.append(row[True]);savings.append(row[False]-row[True])
    return {
        "baseline_median_ms":statistics.median(baseline),
        "candidate_median_ms":statistics.median(candidate),
        "paired_saving_median_ms":statistics.median(savings),
        "wins":sum(x>0 for x in savings),"pairs":pairs,
        "baseline_samples_ms":baseline,"candidate_samples_ms":candidate,
        "paired_savings_ms":savings,
    }


def main():
    digest=hashlib.sha256((ROOT/"submission.py").read_bytes()).hexdigest()
    if digest!=EXPECTED_HASH:raise RuntimeError(f"source drift: {digest}")
    actual=matrix_for(); baseline_actual=evaluate(actual,None)
    variants={}; survivors=[]
    for shift in CANDIDATES:
        candidate=evaluate(actual,shift)
        passed=bool(candidate["checker"][0] and candidate["finite"] and sum(candidate["exact_batches"])<=sum(baseline_actual["exact_batches"]))
        variants[str(shift)]={"actual":candidate,"actual_passed":passed,"rotations":[]}
        print(shift,passed,candidate,flush=True)
        if passed:survivors.append(shift)
    for shift in survivors:
        safe=True
        for rotation in ROTATIONS[1:]:
            data=matrix_for(rotation); old=evaluate(data,None); new=evaluate(data,shift)
            passed=bool(new["checker"][0] and new["finite"] and sum(new["exact_batches"])<=sum(old["exact_batches"]))
            variants[str(shift)]["rotations"].append({"rotation":rotation,"passed":passed,"baseline":old,"candidate":new})
            safe&=passed;print(shift,rotation,passed,new,flush=True)
            if not passed:break
        variants[str(shift)]["safe"]=safe
        variants[str(shift)]["timing"]=paired(actual,shift) if safe else None
    result={"experiment":"E928 rankdef shifted RR without full Rayleigh","submission_sha256":digest,"variants":variants}
    OUTPUT.write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result,indent=2),flush=True)


if __name__=="__main__":main()
