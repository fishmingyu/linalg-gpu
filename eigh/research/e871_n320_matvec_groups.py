"""Sweep cooperative lane groups in the direct-n320 Householder A*v stage.

The production kernel assigns two lanes to each output row.  It therefore
uses only twenty of the CTA's thirty-two warps during the longest dependent
dot product.  Larger lane groups need multiple row waves for n=320, but keep
all warps useful and shorten each dot chain while preserving the exact FP32
Householder algebra.
"""
from __future__ import annotations

import functools
import statistics
import torch

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


OLD = r'''   constexpr int G=2;
   int mlane=tid&(G-1),row=tid/G;
   float product=0.f;
   if(row<length){
    int gr=begin+row;
    for(int j=mlane;j<length;j+=G){
     int gc=begin+j,rr=gr>=gc?gr:gc,cc=gr>=gc?gc:gr;
     product=fmaf(a[rr*(rr+1)/2+cc],V[p*N+gc],product);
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
   }
'''


def replacement(group: int) -> str:
    return rf'''   constexpr int G={group};
   int mlane=tid&(G-1),first_row=tid/G;
   int row_span=blockDim.x/G;
   int row_waves=(length+row_span-1)/row_span;
   float lp=0.f;
   // Every lane executes every wave: __shfl_down_sync retains a full mask
   // even when the final wave contains only a subset of row groups.
   for(int wave=0;wave<row_waves;++wave){{
    int row=first_row+wave*row_span,gr=begin+row;
    float product=0.f;
    if(row<length)for(int j=mlane;j<length;j+=G){{
     int gc=begin+j,rr=gr>=gc?gr:gc,cc=gr>=gc?gc:gr;
     product=fmaf(a[rr*(rr+1)/2+cc],V[p*N+gc],product);
    }}
    #pragma unroll
    for(int sh=G/2;sh;sh>>=1)
      product+=__shfl_down_sync(0xffffffff,product,sh);
    if(mlane==0&&row<length){{
     #pragma unroll
     for(int h=0;h<B;++h)if(h<p)
       product-=V[h*N+gr]*coeff_a[h]+W[h*N+gr]*coeff_b[h];
     W[p*N+gr]=product;
     lp=fmaf(V[p*N+gr],product,lp);
    }}
   }}
'''


@functools.cache
def kernel(group: int):
    name = f"e871_reduce320_{'production' if group == 0 else f'g{group}'}"
    src = sub._e147_reduce320_source().replace(sub._E147_REDUCE320_NAME, name)
    if group == 0:
        return sub.CUDAKernel(sub._fast_nvrtc_compile(src, name), name)
    if src.count(OLD) != 1:
        raise RuntimeError("n320 matvec template changed")
    src = src.replace(OLD, replacement(group), 1)
    return sub.CUDAKernel(sub._fast_nvrtc_compile(src, name), name)


@torch.no_grad()
def reduce(matrix: torch.Tensor, group: int):
    batch = matrix.shape[0]
    saved = torch.empty_like(matrix)
    diagonal = torch.empty((batch, 320), device=matrix.device)
    off = torch.empty_like(diagonal)
    timers = torch.empty((batch, 5), device=matrix.device, dtype=torch.int64)
    kernel(group).launch(
        (batch, 1, 1),
        (1024, 1, 1),
        (matrix, saved, diagonal, off, timers),
        shared_mem=sub._E147_REDUCE320_SHARED_BYTES,
    )
    return saved, diagonal, off, timers


@torch.no_grad()
def leaf(matrix: torch.Tensor, group: int):
    saved, diagonal, off, timers = reduce(matrix, group)
    batch = matrix.shape[0]
    q = torch.empty_like(matrix)
    l = torch.empty_like(diagonal)
    sub._e147_solve320_kernel().launch(
        (batch * 2, 1, 1),
        (512, 1, 1),
        (saved, diagonal, off, q, l, timers),
        shared_mem=sub._E147_SOLVE320_SHARED_BYTES,
    )
    return sub._tensor_wy_backtransform_saved_(q, saved), l


def timed(fn, repeats=8):
    fn()
    torch.cuda.synchronize()
    samples = []
    for _ in range(repeats):
        clear_l2_cache()
        begin, end = torch.cuda.Event(True), torch.cuda.Event(True)
        begin.record()
        out = fn()
        end.record()
        end.synchronize()
        samples.append(begin.elapsed_time(end))
        del out
    return statistics.median(samples), samples


@torch.no_grad()
def projected_input():
    x = generate_input(
        640, 512, 2, benchmark_input_seed(770001), "mixed"
    )
    dense = x[sub.mixed_profile_masks(x)["dense"]].contiguous()
    batch = dense.shape[0]
    basis = sub.normalize_columns_(dense @ dense[:, :, :320])
    eye = torch.eye(512, device=x.device).expand(batch, -1, -1)
    seed = torch.empty((batch, 512, 384), device=x.device)
    seed[:, :, :320] = basis
    seed[:, :, 320:] = eye[:, :, 320:384]
    top = sub.mixed_qr_active(seed, complete=True, module=None)[:, :, :320]
    return top.mT @ dense @ top


@torch.no_grad()
def main():
    matrix = projected_input()
    ref_saved, ref_d, ref_e, _ = reduce(matrix, 0)
    for group in (0, 2, 4, 8, 16, 32):
        reduce_ms, reduce_samples = timed(lambda g=group: reduce(matrix, g))
        leaf_ms, leaf_samples = timed(lambda g=group: leaf(matrix, g), 5)
        saved, d, e, _ = reduce(matrix, group)
        q, l = leaf(matrix, group)
        finite = bool(torch.isfinite(q).all() and torch.isfinite(l).all())
        d_diff = (d - ref_d).abs().amax().item()
        e_diff = (e - ref_e).abs().amax().item()
        saved_diff = (saved - ref_saved).abs().nan_to_num().amax().item()
        try:
            check_implementation(matrix, (q, l))
            correct = True
        except Exception as exc:
            correct = False
            print(f"group={group} correctness_error={exc}")
        print(
            f"group={group} reduce_ms={reduce_ms:.4f} leaf_ms={leaf_ms:.4f} "
            f"finite={finite} correct={correct} d_diff={d_diff:.3g} "
            f"e_diff={e_diff:.3g} saved_diff={saved_diff:.3g} "
            f"reduce_samples={reduce_samples} leaf_samples={leaf_samples}"
        )


if __name__ == "__main__":
    main()
