"""E822: specialize the n256 TF32x3 WMMA packed Cholesky to rank192."""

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
EXPECTED_HASH = "504cd8ce463dc221440f521fd96da83f05715e42c236615fe0e5512248796841"
OUTPUT = ROOT / "results/e822_rank192_wmma_potrf.json"
ORIGINAL_CQR = sub._rankdef_cqr192


def source_hash():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def kernel_name(warps: int) -> str:
    return f"e822_rank192_potrf_wmma_tf32x3_w{warps}"


def kernel_source(warps: int) -> str:
    source = sub._E084_POTRF256_SOURCE
    source = source.replace("constexpr int N = 256;", "constexpr int N = 192;")
    source = source.replace("constexpr int WARPS = 19;", f"constexpr int WARPS = {warps};")
    source = source.replace("__launch_bounds__(608, 1)", f"__launch_bounds__({warps * 32}, 1)")
    source = source.replace("potrf256_strided_tf32x3_w19", kernel_name(warps))
    old = "if (tid == 0) *diagonal_mean = diagonal_scale[matrix_id];"
    new = """if (tid == 0) {
    float total = 0.0f;
    #pragma unroll 1
    for (int axis = 0; axis < N; ++axis)
      total += source[(long long)axis * leading_dimension + axis];
    *diagonal_mean = total * (1.0f / N);
  }"""
    if source.count(old) != 1:
        raise RuntimeError("diagonal scale anchor changed")
    return source.replace(old, new, 1)


_KERNELS = {}


def kernel(warps: int):
    if warps not in _KERNELS:
        name = kernel_name(warps)
        _KERNELS[warps] = sub.CUDAKernel(sub._fast_nvrtc_compile(kernel_source(warps), name), name)
    return _KERNELS[warps]


@torch.no_grad()
def candidate_factor(gram: torch.Tensor, ridge: float, warps: int):
    batch = gram.shape[0]
    lower = torch.empty_like(gram)
    shared = (192 * 193 // 2 + 8 + warps * 5 * 256) * 4
    kernel(warps).launch(
        (batch, 1, 1), (warps * 32, 1, 1),
        (gram, gram, lower, batch, 192, 0, 0, float(ridge)),
        shared_mem=shared,
    )
    return lower


@torch.no_grad()
def production_factor(gram: torch.Tensor, ridge: float):
    lower = torch.empty_like(gram)
    sub._rankdef_potrf192_kernel().launch(
        (gram.shape[0], 1, 1), (256, 1, 1),
        (gram, lower, gram.shape[0], float(ridge)),
        shared_mem=(sub._RANKDEF_N192_TRI + 1) * 4,
    )
    return lower


@contextlib.contextmanager
def patched(warps: int | None):
    if warps is None:
        sub._rankdef_cqr192 = ORIGINAL_CQR
    else:
        @torch.no_grad()
        def candidate(matrix, *, ridge=1.0e-6, gram_precision="highest"):
            previous = torch.get_float32_matmul_precision()
            torch.set_float32_matmul_precision(gram_precision)
            gram = matrix.mT @ matrix
            torch.set_float32_matmul_precision(previous)
            lower = candidate_factor(gram, ridge, warps)
            return sub._rankdef_right_solve192(matrix, lower)
        sub._rankdef_cqr192 = candidate
    try:
        yield
    finally:
        sub._rankdef_cqr192 = ORIGINAL_CQR


def matrix_for(rotation=None):
    declared = 770003 if rotation is None else _combine(770003, rotation)
    return generate_input(640, 512, 0, benchmark_input_seed(declared), "rankdef")


@torch.no_grad()
def parent(matrix, warps):
    with patched(warps): return sub.custom_kernel(matrix)


@torch.no_grad()
def capture_grams(matrix):
    captured = []
    original = sub._rankdef_cqr192
    def wrapper(value, **kwargs):
        previous = torch.get_float32_matmul_precision()
        torch.set_float32_matmul_precision(kwargs.get("gram_precision", "highest"))
        gram = value.mT @ value
        torch.set_float32_matmul_precision(previous)
        captured.append((gram.detach().clone(), float(kwargs.get("ridge", 1.0e-6))))
        return original(value, **kwargs)
    sub._rankdef_cqr192 = wrapper
    try:
        output = sub.custom_kernel(matrix); del output; torch.cuda.synchronize()
    finally: sub._rankdef_cqr192 = original
    return captured


def elapsed(function):
    clear_l2_cache(); begin=torch.cuda.Event(True); end=torch.cuda.Event(True)
    begin.record(); output=function(); end.record(); end.synchronize()
    value=float(begin.elapsed_time(end)); del output; return value


def paired(old,new,pairs):
    old();new();new();old(); a=[];b=[];s=[]
    for i in range(pairs):
        order=((False,old),(True,new)) if not i&1 else ((True,new),(False,old)); row={}
        for label,fn in order: row[label]=elapsed(fn)
        a.append(row[False]);b.append(row[True]);s.append(row[False]-row[True])
    return {"old_median_ms":statistics.median(a),"new_median_ms":statistics.median(b),
            "paired_saving_median_ms":statistics.median(s),"new_wins":sum(x>0 for x in s),
            "old_samples_ms":a,"new_samples_ms":b,"paired_savings_ms":s}


@torch.no_grad()
def main():
    if source_hash()!=EXPECTED_HASH: raise RuntimeError(source_hash())
    if int(torch.cuda.current_stream().cuda_stream)!=int(torch.cuda.default_stream().cuda_stream): raise RuntimeError("default stream required")
    matrix=matrix_for(); grams=capture_grams(matrix)
    if len(grams)!=2: raise RuntimeError(len(grams))
    rows={}
    for warps in (4,8,12,19):
        numerical=[]
        for gram,ridge in grams:
            old=production_factor(gram,ridge); new=candidate_factor(gram,ridge,warps)
            numerical.append({"max_abs":float((old-new).abs().amax().item()),"finite":bool(torch.isfinite(new).all().item())})
        isolated=paired(lambda:tuple(production_factor(g,r) for g,r in grams),
                        lambda warps=warps:tuple(candidate_factor(g,r,warps) for g,r in grams),16)
        checker=list(check_implementation(matrix,parent(matrix,warps))) if isolated["paired_saving_median_ms"]>0.1 else [False,"not run: factor gate"]
        parent_timing=paired(lambda:parent(matrix,None),lambda warps=warps:parent(matrix,warps),20) if checker[0] else None
        rows[str(warps)]={"numerical":numerical,"isolated":isolated,"checker":checker,"parent":parent_timing}
        print(warps,rows[str(warps)],flush=True)
    eligible=[w for w in (4,8,12,19) if rows[str(w)]["parent"] is not None and rows[str(w)]["parent"]["paired_saving_median_ms"]>=0.5]
    selected=max(eligible,key=lambda w:rows[str(w)]["parent"]["paired_saving_median_ms"]) if eligible else None
    rotations=[]
    if selected is not None:
        for rotation in (17,5907,99173,20260703,271828,314159):
            local=matrix_for(rotation); checker=list(check_implementation(local,parent(local,selected)))
            rotations.append({"rotation":rotation,"checker":checker}); print(rotation,checker,flush=True)
            if not checker[0]: break
    result={"experiment":"E822 rank192 WMMA POTRF","submission_sha256":EXPECTED_HASH,
            "rows":rows,"selected":selected,"rotations":rotations,
            "submission_sha256_at_finish":source_hash(),"submission_modified":False}
    OUTPUT.write_text(json.dumps(result,indent=2)+"\n"); print(json.dumps(result,indent=2),flush=True)


if __name__=="__main__": main()
