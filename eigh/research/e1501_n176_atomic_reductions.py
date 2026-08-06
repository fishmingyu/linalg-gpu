"""E1501: one-barrier shared-atomic reductions in the dense n176 kernel."""

from __future__ import annotations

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
from utils import clear_l2_cache


EXPECTED = "7f66a70980ffe2e9b3f1a4206ef12332a6d4f4634e4e49acf803babd9608a400"
OUTPUT = ROOT / "results/e1501_n176_atomic_reductions.json"
NAME = "e1501_reduce176_dense_atomic"
SHARED = (176 * 180 + 2 * 4 * 176 + 176 + 2 * 176 + 2 * 4) * 4


def build():
    source = sub._E185_N176_BLOCK4_REDUCE_SOURCE
    source = source.replace(sub._E185_N176_BLOCK4_REDUCE_NAME, NAME, 1)
    source = source.replace(
        "constexpr int N=176,TRI=N*(N+1)/2,B=4;",
        "constexpr int N=176,STRIDE=180,TRI=N*STRIDE,B=4;",
        1,
    )
    source = source.replace(
        " float*a=sm,*V=a+TRI,*W=V+B*N,*xvec=W+B*N,*scratch=xvec+N;\n"
        " float*coeff_a=scratch+32,*coeff_b=coeff_a+B;",
        " float*a=sm,*V=a+TRI,*W=V+B*N,*xvec=W+B*N,*sums=xvec+N;\n"
        " float*coeff_a=sums+2*N,*coeff_b=coeff_a+B;",
        1,
    )
    source = source.replace(
        " for(int row=0;row<N;++row)if(tid<=row)\n"
        "   a[row*(row+1)/2+tid]=src[row*N+tid];\n"
        " __syncthreads();",
        " for(int index=tid;index<N*N;index+=blockDim.x){\n"
        "   int row=index/N,col=index-row*N;\n"
        "   if(col<=row)a[row*STRIDE+col]=src[index];\n"
        " }\n"
        " for(int index=tid;index<2*N;index+=blockDim.x)sums[index]=0.f;\n"
        " __syncthreads();",
        1,
    )
    replacements = {
        "a[row*(row+1)/2+col]": "a[row*STRIDE+col]",
        "a[col*(col+1)/2+col]": "a[col*STRIDE+col]",
        "a[rr*(rr+1)/2+cc]": "a[rr*STRIDE+cc]",
        "a[packed]": "a[gr*STRIDE+gc]",
        "a[packed+1]": "a[gr*STRIDE+gc+1]",
        "a[(N-1)*N/2+N-2]": "a[(N-1)*STRIDE+N-2]",
        "a[(N-2)*(N-1)/2+N-2]": "a[(N-2)*STRIDE+N-2]",
        "a[(N-1)*N/2+N-1]": "a[(N-1)*STRIDE+N-1]",
    }
    for old, new in replacements.items():
        source = source.replace(old, new)
    source = source.replace("     int packed=gr*(gr+1)/2+gc;\n", "")

    norm_old = '''   #pragma unroll
   for(int sh=16;sh;sh>>=1)
     local+=__shfl_down_sync(0xffffffff,local,sh);
   if(lane==0)scratch[warp]=local;
   __syncthreads();
   float total=tid<24?scratch[tid]:0.f;
   if(tid<32){
    #pragma unroll
    for(int sh=16;sh;sh>>=1)
      total+=__shfl_down_sync(0xffffffff,total,sh);
    if(tid==0)scratch[0]=total;
   }
   __syncthreads();
   float norm=sqrtf(scratch[0]),first=xvec[0];'''
    norm_new = '''   #pragma unroll
   for(int sh=16;sh;sh>>=1)
     local+=__shfl_down_sync(0xffffffff,local,sh);
   if(lane==0&&warp<(length+31)/32)atomicAdd(sums+2*col,local);
   __syncthreads();
   float norm=sqrtf(sums[2*col]),first=xvec[0];'''
    if source.count(norm_old) != 1:
        raise RuntimeError("norm reduction anchor changed")
    source = source.replace(norm_old, norm_new, 1)

    projection_old = '''   #pragma unroll
   for(int sh=16;sh;sh>>=1)
     lp+=__shfl_down_sync(0xffffffff,lp,sh);
   if(lane==0)scratch[warp]=lp;
   __syncthreads();
   total=tid<24?scratch[tid]:0.f;
   if(tid<32){
    #pragma unroll
    for(int sh=16;sh;sh>>=1)
      total+=__shfl_down_sync(0xffffffff,total,sh);
    if(tid==0)scratch[0]=total;
   }
   __syncthreads();
   float projection=scratch[0];'''
    projection_new = '''   #pragma unroll
   for(int sh=16;sh;sh>>=1)
     lp+=__shfl_down_sync(0xffffffff,lp,sh);
   if(lane==0&&warp<(length*G+31)/32)atomicAdd(sums+2*col+1,lp);
   __syncthreads();
   float projection=sums[2*col+1];'''
    if source.count(projection_old) != 1:
        raise RuntimeError("projection reduction anchor changed")
    source = source.replace(projection_old, projection_new, 1)
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source, NAME), NAME)


KERNEL = build()


@torch.no_grad()
def allocate(data):
    values = torch.empty(data.shape[:-1], device=data.device)
    return (
        torch.empty_like(data), values, torch.empty_like(values),
        torch.empty((data.shape[0], 5), device=data.device, dtype=torch.int64),
    )


@torch.no_grad()
def launch(data, work):
    saved, diagonal, off, timers = work
    KERNEL.launch(
        (data.shape[0], 1, 1), (768, 1, 1),
        (data, saved, diagonal, off, timers), shared_mem=SHARED,
    )
    return saved


@torch.no_grad()
def candidate(data):
    work = allocate(data)
    saved, diagonal, off, timers = work
    launch(data, work)
    vectors = torch.empty_like(data); values = torch.empty_like(diagonal)
    sub._e148_solve176_kernel(23, parallel_mgs=True).launch(
        (data.shape[0] * 2, 1, 1), (256, 1, 1),
        (saved, diagonal, off, vectors, values, timers),
        shared_mem=sub._E148_SOLVE176_SHARED_BYTES,
    )
    safe = torch.empty((), device=data.device, dtype=torch.bool)
    sub._e185_n176_output_guard_kernel().launch(
        (1, 1, 1), (32, 1, 1), (values, safe, data.shape[0])
    )
    vectors = sub._tensor_wy_backtransform_saved_(vectors, saved)
    if bool(safe.item()): return vectors, values
    return sub._direct_n176_guarded_eigh(data)


def elapsed(function):
    clear_l2_cache()
    begin = torch.cuda.Event(enable_timing=True); end = torch.cuda.Event(enable_timing=True)
    begin.record(); output = function(); end.record(); end.synchronize()
    value = float(begin.elapsed_time(end)); del output
    return value


def paired(functions, pairs=40):
    for function in functions.values():
        for _ in range(4): function()
    torch.cuda.synchronize()
    samples = {name: [] for name in functions}; savings = []
    names = tuple(functions)
    for repeat in range(pairs):
        order = names if not repeat & 1 else tuple(reversed(names))
        row = {name: elapsed(functions[name]) for name in order}
        for name in names: samples[name].append(row[name])
        savings.append(row[names[0]] - row[names[1]])
    return {
        "medians_ms": {name: statistics.median(values) for name, values in samples.items()},
        "paired_saving_ms": statistics.median(savings),
        "wins": sum(value > 0 for value in savings), "pairs": pairs,
        "samples_ms": samples, "savings_ms": savings,
    }


@torch.no_grad()
def main():
    digest = hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()
    if digest != EXPECTED: raise RuntimeError(f"source drift: {digest}")
    data = generate_input(40, 176, 1, benchmark_input_seed(423011), "dense")
    work = allocate(data)
    output = candidate(data)
    result = {
        "experiment": "E1501 n176 shared atomic reductions",
        "submission_sha256": digest,
        "checker": list(check_implementation(data, output)),
        "reduce": paired({"base": lambda: sub._e185_reduce176_block4_kernel().launch(
            (40, 1, 1), (768, 1, 1), (data, *work),
            shared_mem=sub._E185_N176_BLOCK4_SHARED_BYTES),
            "candidate": lambda: launch(data, work)}),
        "parent": paired({"base": lambda: sub.custom_kernel(data), "candidate": lambda: candidate(data)}),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__": main()
