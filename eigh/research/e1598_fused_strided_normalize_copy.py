"""E1598: fuse projector-slice materialization with column normalization."""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import inspect
import json
import math
from pathlib import Path
import statistics

import torch
import triton
import triton.language as tl
from triton.language.extra import cuda as tl_cuda

import submission as sub
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "7efd73881f2c2b365c0658dba9e3e9b360e70e0867223e402b1073f6c0721ad1"
OUTPUT = ROOT / "results/e1598_fused_strided_normalize_copy.json"
ORIGINAL_ROOT = sub.reuse_zero_root_split
ORIGINAL_LAPACK_CHILD = sub._lapack_even_child_one_sided256
ORIGINAL_RANKDEF_CHILD = sub._rankdef_positive192_child_split_one_sided
CASES = {
    "rankdef512": (640, 512, 0, 770003, "rankdef"),
    "lapack512": (640, 512, 0, 780001, "lapack_dense_even_spectrum"),
    "mixed512": (640, 512, 2, 770001, "mixed"),
}
ROTATIONS = (17, 5907, 99173, 20260703)


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


@triton.jit
def normalize_copy_kernel(
    source, output, source_batch_stride, source_row_stride,
    rows: tl.constexpr, columns: tl.constexpr,
    block_rows: tl.constexpr, block_columns: tl.constexpr,
):
    program = tl.program_id(0)
    column_blocks: tl.constexpr = triton.cdiv(columns, block_columns)
    batch = program // column_blocks
    column_block = program - batch * column_blocks
    row = tl.arange(0, block_rows)[:, None]
    column = column_block * block_columns + tl.arange(0, block_columns)[None, :]
    mask = (row < rows) & (column < columns)
    tl_cuda.gdc_wait()
    value = tl.load(
        source + batch * source_batch_stride + row * source_row_stride + column,
        mask=mask, other=0.0,
    ).to(tl.float32)
    inverse_norm = tl.rsqrt(tl.maximum(tl.sum(value * value, axis=0), 1.0e-40))
    tl.store(
        output + batch * rows * columns + row * columns + column,
        value * inverse_norm, mask=mask,
    )
    tl_cuda.gdc_launch_dependents()


@torch.no_grad()
def normalize_copy(matrix):
    batch, rows, columns = matrix.shape
    output = torch.empty((batch, rows, columns), device=matrix.device, dtype=matrix.dtype)
    block_columns = 16
    normalize_copy_kernel[(batch * triton.cdiv(columns, block_columns),)](
        matrix, output, matrix.stride(0), matrix.stride(1),
        rows=rows, columns=columns,
        block_rows=triton.next_power_of_2(rows), block_columns=block_columns,
        num_warps=8, num_stages=1, launch_pdl=True,
    )
    return output


def replace_function(original, function_name, old):
    source = inspect.getsource(original)
    if source.count(old) != 1:
        raise RuntimeError(f"{function_name} anchor drift: {source.count(old)}")
    namespace = dict(sub.__dict__)
    namespace["_e1598_normalize_copy"] = normalize_copy
    source = source.replace(old, "low =_e1598_normalize_copy (low_projector [:,:,:rank ])" if "low_projector" in old else "low =_e1598_normalize_copy (low_operator [:,:,:rank ])", 1)
    exec(source, namespace)
    return namespace[function_name]


CANDIDATE_ROOT = replace_function(
    ORIGINAL_ROOT, "reuse_zero_root_split",
    "low =low_projector [:,:,:rank ].contiguous ()\n        normalize_columns_ (low )",
)
CANDIDATE_LAPACK_CHILD = replace_function(
    ORIGINAL_LAPACK_CHILD, "_lapack_even_child_one_sided256",
    "low =low_operator [:,:,:rank ].contiguous ()\n    normalize_columns_ (low )",
)
CANDIDATE_RANKDEF_CHILD = replace_function(
    ORIGINAL_RANKDEF_CHILD, "_rankdef_positive192_child_split_one_sided",
    "low =low_operator [:,:,:rank ].contiguous ()\n    low =normalize_columns_ (low )",
)


@contextmanager
def patched(enabled):
    if enabled:
        sub.reuse_zero_root_split = CANDIDATE_ROOT
        sub._lapack_even_child_one_sided256 = CANDIDATE_LAPACK_CHILD
        sub._rankdef_positive192_child_split_one_sided = CANDIDATE_RANKDEF_CHILD
    try: yield
    finally:
        sub.reuse_zero_root_split = ORIGINAL_ROOT
        sub._lapack_even_child_one_sided256 = ORIGINAL_LAPACK_CHILD
        sub._rankdef_positive192_child_split_one_sided = ORIGINAL_RANKDEF_CHILD


def make_data(spec, rotation=None):
    batch,n,cond,declared,case=spec
    if rotation is not None: declared=_combine(declared,rotation)
    return generate_input(batch,n,cond,benchmark_input_seed(declared),case)


@torch.no_grad()
def run(data,enabled):
    with patched(enabled): return sub.custom_kernel(data)


def elapsed(function):
    clear_l2_cache(); begin=torch.cuda.Event(True); end=torch.cuda.Event(True)
    begin.record(); output=function(); end.record(); end.synchronize()
    value=float(begin.elapsed_time(end)); del output; return value


def paired(data,pairs=32):
    functions={"production":lambda:run(data,False),"candidate":lambda:run(data,True)}
    for function in functions.values(): function()
    torch.cuda.synchronize(); samples={name:[] for name in functions}
    for index in range(pairs):
        order=tuple(functions) if index%2==0 else tuple(reversed(functions))
        for name in order: samples[name].append(elapsed(functions[name]))
    savings=[a-b for a,b in zip(samples["production"],samples["candidate"])]
    return {"medians_ms":{name:statistics.median(row) for name,row in samples.items()},
            "samples_ms":samples,"paired_saving_median_ms":statistics.median(savings),
            "wins":sum(value>0 for value in savings),"pairs":pairs}


def main():
    if digest()!=EXPECTED: raise RuntimeError(digest())
    result={"experiment":"E1598 fused strided normalize-copy","submission_sha256":digest(),
            "default_queue_only":True,"cases":{}}
    log_gain=0.0; all_safe=True
    for label,spec in CASES.items():
        data=make_data(spec); old,new=run(data,False),run(data,True)
        equality={"vectors":bool(torch.equal(old[0],new[0])),"values":bool(torch.equal(old[1],new[1])),
                  "vectors_max_abs":float((old[0]-new[0]).abs().amax()),
                  "values_max_abs":float((old[1]-new[1]).abs().amax())}
        checker=list(check_implementation(data,new)); safe=checker[0] and equality["vectors"] and equality["values"]
        all_safe &= safe; timing=paired(data) if safe else None
        if timing is not None: log_gain+=math.log(timing["medians_ms"]["production"]/timing["medians_ms"]["candidate"])
        result["cases"][label]={"equality":equality,"checker":checker,"timing":timing}
        print(label,equality,checker,timing,flush=True); del data,old,new
    result["log_speedup_sum"]=log_gain; result["projected_full13_factor"]=math.exp(-log_gain/13)
    result["rotations"]=[]
    if all_safe and log_gain>=0.015:
        for label,spec in CASES.items():
            for rotation in ROTATIONS:
                data=make_data(spec,rotation); old,new=run(data,False),run(data,True)
                row={"case":label,"rotation":rotation,"checker":list(check_implementation(data,new)),
                     "vectors_bitwise":bool(torch.equal(old[0],new[0])),"values_bitwise":bool(torch.equal(old[1],new[1]))}
                result["rotations"].append(row); print("rotation",row,flush=True)
                if not row["checker"][0]: break
    promote=bool(len(result["rotations"])==len(CASES)*len(ROTATIONS)
                 and all(row["checker"][0] and row["vectors_bitwise"] and row["values_bitwise"] for row in result["rotations"]))
    result.update({"kill_criteria":{"aggregate_log_gain":0.015},"promote":promote,
                   "decision":"PROMOTE" if promote else "NO_GO","submission_sha256_at_finish":digest(),"submission_modified":False})
    OUTPUT.write_text(json.dumps(result,indent=2)+"\n"); print(json.dumps({"log_gain":log_gain,"factor":result["projected_full13_factor"],"promote":promote},indent=2),flush=True)


if __name__=="__main__": main()
