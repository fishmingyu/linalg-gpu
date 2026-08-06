"""E1498: static noinline G=4/8/16 matvec helpers for late n176 panels."""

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


EXPECTED = "60029b20fd297b98d128eb3807a8ed47a74532200d25f10da413a10a9c925cbc"
OUTPUT = ROOT / "results/e1498_n176_static_matvec_helpers.json"
STRIDE = 180
SHARED = (176 * STRIDE + 2 * 4 * 176 + 176 + 32 + 2 * 4) * 4
VARIANTS = ("base", "g48", "g4816")


HELPER = r'''
template<int G>
__device__ __noinline__ float e1498_matvec(
    int tid, int begin, int length, int p,
    float* a, float* V, float* W, float* coeff_a, float* coeff_b) {
  constexpr int N=176,B=4,STRIDE=180;
  const int mlane=tid&(G-1),row=tid/G;
  float product=0.f;
  if(row<length){
    const int gr=begin+row;
    for(int j=mlane;j<length;j+=G){
      const int gc=begin+j,rr=gr>=gc?gr:gc,cc=gr>=gc?gc:gr;
      product=fmaf(a[rr*STRIDE+cc],V[p*N+gc],product);
    }
  }
  #pragma unroll
  for(int sh=G/2;sh;sh>>=1)
    product+=__shfl_down_sync(0xffffffff,product,sh);
  float lp=0.f;
  if(mlane==0&&row<length){
    const int gr=begin+row;
    #pragma unroll
    for(int h=0;h<B;++h)if(h<p)
      product-=V[h*N+gr]*coeff_a[h]+W[h*N+gr]*coeff_b[h];
    W[p*N+gr]=product;
    lp=V[p*N+gr]*product;
  }
  return lp;
}
'''


OLD = '''   constexpr int G=4;
   int mlane=tid&(G-1),row=tid/G;
   float product=0.f;
   if(row<length){
    int gr=begin+row;
    for(int j=mlane;j<length;j+=G){
     int gc=begin+j,rr=gr>=gc?gr:gc,cc=gr>=gc?gc:gr;
     product=fmaf(a[rr*STRIDE+cc],V[p*N+gc],product);
    }
   }
   #pragma unroll
   for(int sh=G/2;sh;sh>>=1)
     product+=__shfl_down_sync(0xffffffff,product,sh);
   float lp=0.f;
   if(mlane==0&&row<length){
    int gr=begin+row;
    #pragma unroll
    for(int h=0;h<B;++h)if(h<p)
      product-=V[h*N+gr]*coeff_a[h]+W[h*N+gr]*coeff_b[h];
    W[p*N+gr]=product;
    lp=V[p*N+gr]*product;
   }'''


def dense_source(name):
    source = sub._E185_N176_BLOCK4_REDUCE_SOURCE
    source = source.replace("#include <cuda_runtime.h>", "#include <cuda_runtime.h>\n" + HELPER, 1)
    source = source.replace(sub._E185_N176_BLOCK4_REDUCE_NAME, name, 1)
    source = source.replace(
        "constexpr int N=176,TRI=N*(N+1)/2,B=4;",
        f"constexpr int N=176,STRIDE={STRIDE},TRI=N*STRIDE,B=4;",
        1,
    )
    source = source.replace(
        " for(int row=0;row<N;++row)if(tid<=row)\n"
        "   a[row*(row+1)/2+tid]=src[row*N+tid];",
        " for(int index=tid;index<N*N;index+=blockDim.x){\n"
        "   int row=index/N,col=index-row*N;\n"
        "   if(col<=row)a[row*STRIDE+col]=src[index];\n"
        " }",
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
    return source.replace("     int packed=gr*(gr+1)/2+gc;\n", "")


def build(variant):
    name = f"e1498_reduce176_dense_{variant}"
    source = dense_source(name)
    if source.count(OLD) != 1:
        raise RuntimeError("matvec source anchor changed")
    if variant == "base":
        replacement = "   float lp=e1498_matvec<4>(tid,begin,length,p,a,V,W,coeff_a,coeff_b);"
    elif variant == "g48":
        replacement = "   float lp=length>96?e1498_matvec<4>(tid,begin,length,p,a,V,W,coeff_a,coeff_b):e1498_matvec<8>(tid,begin,length,p,a,V,W,coeff_a,coeff_b);"
    else:
        replacement = "   float lp=length>96?e1498_matvec<4>(tid,begin,length,p,a,V,W,coeff_a,coeff_b):(length>48?e1498_matvec<8>(tid,begin,length,p,a,V,W,coeff_a,coeff_b):e1498_matvec<16>(tid,begin,length,p,a,V,W,coeff_a,coeff_b));"
    source = source.replace(OLD, replacement, 1)
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source, name), name)


KERNELS = {variant: build(variant) for variant in VARIANTS}


@torch.no_grad()
def allocate(data):
    values = torch.empty(data.shape[:-1], device=data.device)
    return (
        torch.empty_like(data), values, torch.empty_like(values),
        torch.empty((data.shape[0], 5), device=data.device, dtype=torch.int64),
    )


@torch.no_grad()
def launch(data, variant, work):
    saved, diagonal, off, timers = work
    KERNELS[variant].launch(
        (data.shape[0], 1, 1), (768, 1, 1),
        (data, saved, diagonal, off, timers), shared_mem=SHARED,
    )
    return saved


def elapsed(function):
    clear_l2_cache()
    begin = torch.cuda.Event(enable_timing=True); end = torch.cuda.Event(enable_timing=True)
    begin.record(); output = function(); end.record(); end.synchronize()
    value = float(begin.elapsed_time(end)); del output
    return value


@torch.no_grad()
def main():
    digest = hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()
    if digest != EXPECTED:
        raise RuntimeError(f"source drift: {digest}")
    data = generate_input(40, 176, 1, benchmark_input_seed(423011), "dense")
    works = {variant: allocate(data) for variant in VARIANTS}
    for variant in VARIANTS:
        for _ in range(4): launch(data, variant, works[variant])
    torch.cuda.synchronize()
    samples = {variant: [] for variant in VARIANTS}
    for repeat in range(40):
        order = VARIANTS if not repeat & 1 else tuple(reversed(VARIANTS))
        for variant in order:
            samples[variant].append(elapsed(lambda variant=variant: launch(data, variant, works[variant])))
    medians = {variant: statistics.median(values) for variant, values in samples.items()}
    selected = min(medians, key=medians.get)
    saved, diagonal, off, timers = works[selected]
    launch(data, selected, works[selected])
    vectors = torch.empty_like(data); values = torch.empty_like(diagonal)
    sub._e148_solve176_kernel(23, parallel_mgs=True).launch(
        (data.shape[0] * 2, 1, 1), (256, 1, 1),
        (saved, diagonal, off, vectors, values, timers),
        shared_mem=sub._E148_SOLVE176_SHARED_BYTES,
    )
    vectors = sub._tensor_wy_backtransform_saved_(vectors, saved)
    result = {
        "experiment": "E1498 n176 static matvec helpers",
        "submission_sha256": digest,
        "medians_ms": medians,
        "samples_ms": samples,
        "selected": selected,
        "selected_checker": list(check_implementation(data, (vectors, values))),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
