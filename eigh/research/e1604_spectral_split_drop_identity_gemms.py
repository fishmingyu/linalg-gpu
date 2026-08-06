"""E1604: replace the first projector@identity range GEMMs by projector slices."""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import inspect
import json
import math
from pathlib import Path
import statistics

import torch

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "7efd73881f2c2b365c0658dba9e3e9b360e70e0867223e402b1073f6c0721ad1"
OUTPUT = ROOT / "results/e1604_spectral_split_drop_identity_gemms.json"
ORIGINAL_ASYMMETRIC = sub._asymmetric_split_finish
ORIGINAL_SPLIT = sub.spectral_split_fast_cholesky
CASES = {
    "dense512": (640, 512, 2, 1029, "dense"),
    "dense1024": (60, 1024, 2, 75342, "dense"),
    "dense2048": (8, 2048, 1, 224466, "dense"),
    "mixed512": (640, 512, 2, 770001, "mixed"),
    "mixed1024": (60, 1024, 2, 770002, "mixed"),
    "rankdef512": (640, 512, 0, 770003, "rankdef"),
    "nearrank1024": (60, 1024, 0, 770005, "nearrank"),
    "lapack512": (640, 512, 0, 780001, "lapack_dense_even_spectrum"),
    "geometric1024": (60, 1024, 0, 780007, "lapack_dense_geometric_spectrum"),
}


def digest(): return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def make_asymmetric():
    source = inspect.getsource(ORIGINAL_ASYMMETRIC)
    replacements = (
        ("for _ in range (range_iterations //reorthogonalize_every ):\n            low =operator @low ",
         "for checkpoint in range (range_iterations //reorthogonalize_every ):\n            low =(operator [:,:,:low .shape [-1 ]]if checkpoint ==0 else operator @low )"),
        ("for iteration in range (range_iterations ):\n            low =low_projector @low ",
         "for iteration in range (range_iterations ):\n            low =(low_projector [:,:,:low .shape [-1 ]].contiguous ()if iteration ==0 else low_projector @low )"),
        ("high =eye [:,:,rank :].clone ()\n            torch .set_float32_matmul_precision (previous )\n            for _ in range (high_iterations ):\n                high =high_projector @high \n                if normalize_high :\n                    normalize_columns_ (high )",
         "torch .set_float32_matmul_precision (previous )\n            if high_iterations :\n                high =high_projector [:,:,rank :].contiguous ()\n                if normalize_high :\n                    normalize_columns_ (high )\n                for _ in range (1 ,high_iterations ):\n                    high =high_projector @high \n                    if normalize_high :\n                        normalize_columns_ (high )\n            else :\n                high =eye [:,:,rank :].clone ()"),
    )
    for old, new in replacements:
        if source.count(old) != 1: raise RuntimeError(("asymmetric", source.count(old), old[:40]))
        source = source.replace(old, new, 1)
    namespace = dict(sub.__dict__); exec(source, namespace)
    return namespace["_asymmetric_split_finish"]


CANDIDATE_ASYMMETRIC = make_asymmetric()


def make_split():
    source = inspect.getsource(ORIGINAL_SPLIT)
    start = source.index("    low =eye [:,:,:rank ]")
    end = source.index("    previous_precision", start)
    old = source[start:end]
    new = '''    low =eye [:,:,:rank ]
    high =eye [:,:,rank :]
    can_power =(power_range_iteration and reorthogonalize_every >1 and range_iterations %reorthogonalize_every ==0 and reorthogonalize_every &(reorthogonalize_every -1 )==0 )
    if can_power :
        if joined_power_range :
            operators =torch .cat ((low_projector ,high_projector ),dim =0 )
            power =1
            while power <reorthogonalize_every :
                operators =operators @operators
                power *=2
            checkpoints =range_iterations //reorthogonalize_every
            joined =None
            for checkpoint in range (checkpoints ):
                if checkpoint ==0 :
                    joined =torch .cat ((operators [:batch ,:,:,:rank ],operators [batch :,:,rank :]),dim =0 )
                else :
                    joined =operators @joined
                if skip_final_high_checkpoint and checkpoint +1 ==checkpoints :
                    low =orthogonalize_fn (joined [:batch ],passes =range_cholesky_passes ,ridge =1e-6 ,final_ridge =1e-8 ,inverse_precision =block_inverse_precision ,)
                    high =joined [batch :]
                else :
                    joined =orthogonalize_fn (joined ,passes =range_cholesky_passes ,ridge =1e-6 ,final_ridge =1e-8 ,inverse_precision =block_inverse_precision ,)
                    low ,high =joined [:batch ],joined [batch :]
        else :
            low_operator =low_projector
            high_operator =high_projector
            power =1
            while power <reorthogonalize_every :
                low_operator =low_operator @low_operator
                high_operator =high_operator @high_operator
                power *=2
            checkpoints =range_iterations //reorthogonalize_every
            for checkpoint in range (checkpoints ):
                if checkpoint ==0 :
                    low =low_operator [:,:,:rank ]
                    high =high_operator [:,:,rank :]
                else :
                    low =low_operator @low
                    high =high_operator @high
                if skip_final_high_checkpoint and checkpoint +1 ==checkpoints :
                    low =orthogonalize_fn (low ,passes =range_cholesky_passes ,ridge =1e-6 ,final_ridge =1e-8 ,inverse_precision =block_inverse_precision ,)
                else :
                    joined =orthogonalize_fn (torch .cat ((low ,high ),dim =0 ),passes =range_cholesky_passes ,ridge =1e-6 ,final_ridge =1e-8 ,inverse_precision =block_inverse_precision ,)
                    low ,high =joined [:batch ],joined [batch :]
    else :
        for iteration in range (range_iterations ):
            if iteration ==0 :
                low =low_projector [:,:,:rank ].contiguous ()
                high =high_projector [:,:,rank :].contiguous ()
            else :
                low =low_projector @low
                high =high_projector @high
            if (iteration +1 )%reorthogonalize_every ==0 :
                if skip_final_high_checkpoint and iteration +1 ==range_iterations :
                    low =orthogonalize_fn (low ,passes =range_cholesky_passes ,ridge =1e-6 ,final_ridge =1e-8 ,inverse_precision =block_inverse_precision ,)
                else :
                    joined =orthogonalize_fn (torch .cat ((low ,high ),dim =0 ),passes =range_cholesky_passes ,ridge =1e-6 ,final_ridge =1e-8 ,inverse_precision =block_inverse_precision ,)
                    low ,high =joined [:batch ],joined [batch :]
            else :
                normalize_columns_ (low )
                normalize_columns_ (high )
'''
    namespace = dict(sub.__dict__)
    namespace["_asymmetric_split_finish"] = CANDIDATE_ASYMMETRIC
    exec(source[:start] + new + source[end:], namespace)
    return namespace["spectral_split_fast_cholesky"]


CANDIDATE_SPLIT = make_split()


@contextmanager
def patched(enabled):
    sub._asymmetric_split_finish = CANDIDATE_ASYMMETRIC if enabled else ORIGINAL_ASYMMETRIC
    sub.spectral_split_fast_cholesky = CANDIDATE_SPLIT if enabled else ORIGINAL_SPLIT
    try: yield
    finally:
        sub._asymmetric_split_finish = ORIGINAL_ASYMMETRIC
        sub.spectral_split_fast_cholesky = ORIGINAL_SPLIT


@torch.no_grad()
def run(data, enabled):
    with patched(enabled): return sub.custom_kernel(data)


def elapsed(fn):
    clear_l2_cache(); begin, end = torch.cuda.Event(True), torch.cuda.Event(True)
    begin.record(); output = fn(); end.record(); end.synchronize()
    value = float(begin.elapsed_time(end)); del output
    return value


def paired(data, pairs=20):
    functions = {"production": lambda: run(data, False), "candidate": lambda: run(data, True)}
    for fn in functions.values(): fn()
    torch.cuda.synchronize(); samples = {name: [] for name in functions}
    for index in range(pairs):
        order = tuple(functions) if index %2 ==0 else tuple(reversed(functions))
        for name in order: samples[name].append(elapsed(functions[name]))
    saving = [a-b for a,b in zip(samples["production"], samples["candidate"])]
    return {"medians_ms": {name: statistics.median(row) for name,row in samples.items()},
            "paired_saving_median_ms": statistics.median(saving),
            "wins": sum(value>0 for value in saving), "pairs": pairs}


def main():
    if digest() != EXPECTED: raise RuntimeError(digest())
    result = {"experiment": "E1604 spectral split identity GEMM elimination", "submission_sha256": digest(), "cases": {}}
    total_log=0.0; all_safe=True
    for label,spec in CASES.items():
        batch,n,cond,declared,case=spec
        data=generate_input(batch,n,cond,benchmark_input_seed(declared),case)
        pristine=data.clone(); old,new=run(data,False),run(data,True)
        checker=list(check_implementation(data,new))
        equality={"vectors_bitwise":bool(torch.equal(old[0],new[0])),"values_bitwise":bool(torch.equal(old[1],new[1])),
                  "vectors_max_abs":float((old[0]-new[0]).abs().amax()),"values_max_abs":float((old[1]-new[1]).abs().amax()),
                  "input_unchanged":bool(torch.equal(data,pristine))}
        safe=checker[0] and equality["input_unchanged"]; all_safe &= safe
        timing=paired(data) if safe else None
        if timing: total_log += math.log(timing["medians_ms"]["production"]/timing["medians_ms"]["candidate"])
        result["cases"][label]={"checker":checker,"equality":equality,"timing":timing}
        print(label,checker,equality,timing,flush=True); del data,pristine,old,new
    result.update({"aggregate_log_gain":total_log,"projected_full13_factor":math.exp(-total_log/13),
                   "public_safe":all_safe,"submission_sha256_at_finish":digest(),"submission_modified":False})
    OUTPUT.write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps({"log_gain":total_log,"factor":result["projected_full13_factor"],"safe":all_safe}),flush=True)


if __name__=="__main__": main()
