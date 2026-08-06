"""Remove redundant CTA barriers from the direct-n320 Householder reducer."""
from __future__ import annotations

import functools
import torch

import submission as sub
from reference import check_implementation
from research.e871_n320_matvec_groups import projected_input, timed


NORM_OLD = r'''   if(lane==0)scratch[warp]=local;
   __syncthreads();
   float total=tid<32?scratch[tid]:0.f;
   if(tid<32){
    #pragma unroll
    for(int sh=16;sh;sh>>=1)
      total+=__shfl_down_sync(0xffffffff,total,sh);
    if(tid==0)scratch[0]=total;
   }
   __syncthreads();
   float norm=sqrtf(scratch[0]),first=xvec[0];
'''

NORM_NEW = r'''   if(lane==0)scratch[warp]=local;
   __syncthreads();
   // Replicate the tiny 32-value final reduction in every warp.  This costs
   // five shuffles per warp but removes the second CTA-wide producer/consumer
   // barrier and broadcasts the result with a warp shuffle.
   float total=scratch[lane];
   #pragma unroll
   for(int sh=16;sh;sh>>=1)
     total+=__shfl_down_sync(0xffffffff,total,sh);
   total=__shfl_sync(0xffffffff,total,0);
   float norm=sqrtf(total),first=xvec[0];
'''

PROJECTION_OLD = r'''   if(lane==0)scratch[warp]=lp;
   __syncthreads();
   total=tid<32?scratch[tid]:0.f;
   if(tid<32){
    #pragma unroll
    for(int sh=16;sh;sh>>=1)
      total+=__shfl_down_sync(0xffffffff,total,sh);
    if(tid==0)scratch[0]=total;
   }
   __syncthreads();
   float projection=scratch[0];
'''

PROJECTION_NEW = r'''   if(lane==0)scratch[warp]=lp;
   __syncthreads();
   total=scratch[lane];
   #pragma unroll
   for(int sh=16;sh;sh>>=1)
     total+=__shfl_down_sync(0xffffffff,total,sh);
   total=__shfl_sync(0xffffffff,total,0);
   float projection=total;
'''

V_WRITE_OLD = r'''   for(int i=tid;i<length;i+=blockDim.x){
    float value=xvec[i];
    if(i==0)value-=beta;
    value*=inv;
    V[p*N+begin+i]=value;
    sv[col*N+begin+i]=value;
   }
   __syncthreads();
'''

COEFF_OLD = r'''    for(int i=lane;i<length;i+=32){
     int row=begin+i;
     da=fmaf(W[warp*N+row],V[p*N+row],da);
     db=fmaf(V[warp*N+row],V[p*N+row],db);
    }
'''

COEFF_NEW = r'''    for(int i=lane;i<length;i+=32){
     int row=begin+i;
     float vp=(xvec[i]-(i==0?beta:0.f))*inv;
     da=fmaf(W[warp*N+row],vp,da);
     db=fmaf(V[warp*N+row],vp,db);
    }
'''

MATVEC_OLD = r'''     int gc=begin+j,rr=gr>=gc?gr:gc,cc=gr>=gc?gc:gr;
     product=fmaf(a[rr*(rr+1)/2+cc],V[p*N+gc],product);
'''

MATVEC_NEW = r'''     int gc=begin+j,rr=gr>=gc?gr:gc,cc=gr>=gc?gc:gr;
     float vj=(xvec[j]-(j==0?beta:0.f))*inv;
     product=fmaf(a[rr*(rr+1)/2+cc],vj,product);
'''

LP_OLD = r'''    W[p*N+gr]=product;
    lp=V[p*N+gr]*product;
'''

LP_NEW = r'''    W[p*N+gr]=product;
    float vr=(xvec[row]-(row==0?beta:0.f))*inv;
    lp=vr*product;
'''

FINAL_OLD = r'''   for(int i=tid;i<length;i+=blockDim.x){
    int gr=begin+i;
    W[p*N+gr]=2.f*(W[p*N+gr]-projection*V[p*N+gr]);
   }
   __syncthreads();
'''

FINAL_NEW = r'''   for(int i=tid;i<length;i+=blockDim.x){
    int gr=begin+i;
    float vp=(xvec[i]-(i==0?beta:0.f))*inv;
    V[p*N+gr]=vp;
    sv[col*N+gr]=vp;
    W[p*N+gr]=2.f*(W[p*N+gr]-projection*vp);
   }
   __syncthreads();
'''


def transform(source: str, replicated_reduce: bool, onfly_v: bool) -> str:
    if replicated_reduce:
        for old, new in ((NORM_OLD, NORM_NEW),
                         (PROJECTION_OLD, PROJECTION_NEW)):
            if source.count(old) != 1:
                raise RuntimeError("reduction template changed")
            source = source.replace(old, new, 1)
    if onfly_v:
        for old, new in (
            (V_WRITE_OLD, ""),
            (COEFF_OLD, COEFF_NEW),
            (MATVEC_OLD, MATVEC_NEW),
            (LP_OLD, LP_NEW),
            (FINAL_OLD, FINAL_NEW),
        ):
            if source.count(old) != 1:
                raise RuntimeError(f"V template changed: {old[:32]!r}")
            source = source.replace(old, new, 1)
    return source


@functools.cache
def kernel(replicated_reduce: bool, onfly_v: bool):
    name = f"e872_reduce320_r{int(replicated_reduce)}v{int(onfly_v)}"
    source = sub._e147_reduce320_source().replace(
        sub._E147_REDUCE320_NAME, name
    )
    source = transform(source, replicated_reduce, onfly_v)
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source, name), name)


@torch.no_grad()
def reduce(matrix, replicated_reduce: bool, onfly_v: bool):
    batch = matrix.shape[0]
    saved = torch.empty_like(matrix)
    diagonal = torch.empty((batch, 320), device=matrix.device)
    off = torch.empty_like(diagonal)
    timers = torch.empty((batch, 5), device=matrix.device, dtype=torch.int64)
    kernel(replicated_reduce, onfly_v).launch(
        (batch, 1, 1), (1024, 1, 1),
        (matrix, saved, diagonal, off, timers),
        shared_mem=sub._E147_REDUCE320_SHARED_BYTES,
    )
    return saved, diagonal, off, timers


@torch.no_grad()
def leaf(matrix, replicated_reduce: bool, onfly_v: bool):
    saved, diagonal, off, timers = reduce(
        matrix, replicated_reduce, onfly_v
    )
    batch = matrix.shape[0]
    q = torch.empty_like(matrix)
    l = torch.empty_like(diagonal)
    sub._e147_solve320_kernel().launch(
        (batch * 2, 1, 1), (512, 1, 1),
        (saved, diagonal, off, q, l, timers),
        shared_mem=sub._E147_SOLVE320_SHARED_BYTES,
    )
    return sub._tensor_wy_backtransform_saved_(q, saved), l


@torch.no_grad()
def main():
    matrix = projected_input()
    ref_saved, ref_d, ref_e, _ = reduce(matrix, False, False)
    for replicated_reduce, onfly_v in (
        (False, False), (True, False), (False, True), (True, True)
    ):
        args = replicated_reduce, onfly_v
        reduce_ms, reduce_samples = timed(lambda: reduce(matrix, *args))
        leaf_ms, leaf_samples = timed(lambda: leaf(matrix, *args), 6)
        saved, d, e, _ = reduce(matrix, *args)
        q, l = leaf(matrix, *args)
        try:
            check_implementation(matrix, (q, l))
            correct = True
        except Exception as exc:
            correct = False
            print(f"args={args} correctness_error={exc}")
        print(
            f"replicated={replicated_reduce} onfly_v={onfly_v} "
            f"reduce_ms={reduce_ms:.4f} leaf_ms={leaf_ms:.4f} "
            f"correct={correct} d_diff={(d-ref_d).abs().amax().item():.3g} "
            f"e_diff={(e-ref_e).abs().amax().item():.3g} "
            f"saved_diff={(saved-ref_saved).abs().nan_to_num().amax().item():.3g} "
            f"reduce_samples={reduce_samples} leaf_samples={leaf_samples}"
        )


if __name__ == "__main__":
    main()
