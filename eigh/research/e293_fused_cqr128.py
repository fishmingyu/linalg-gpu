"""Fuse LAPACK child n256x128 POTRF and right-TRSM in one FP32 CTA."""

from __future__ import annotations

from contextlib import contextmanager
from functools import lru_cache
import statistics

import torch

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


NAME = "e293_cqr128_factor_solve_rows256"
N = 128
ROWS = 256
TRI = N * (N + 1) // 2
SHARED = (TRI + 1 + N * ROWS) * 4


SOURCE = r'''
#include <cuda_runtime.h>
constexpr int N=128, ROWS=256, TRI=N*(N+1)/2, PANEL=16;
__device__ __forceinline__ int pidx(int r,int c){return r*(r+1)/2+c;}
extern "C" __global__ __launch_bounds__(256,1)
void e293_cqr128_factor_solve_rows256(
 const float*__restrict__ matrix,const float*__restrict__ gram,
 float*__restrict__ output,int batch,float ridge){
 int bid=blockIdx.x,tid=threadIdx.x;if(bid>=batch)return;
 extern __shared__ float sm[];float*factor=sm,*mean=factor+TRI,*rhs=mean+1;
 const float*g=gram+(long long)bid*N*N;
 const float*x=matrix+(long long)bid*ROWS*N;
 float*y=output+(long long)bid*ROWS*N;
 for(int idx=tid;idx<N*N;idx+=blockDim.x){int r=idx/N,c=idx-r*N;
   if(r>=c)factor[pidx(r,c)]=g[idx];}
 for(int idx=tid;idx<N*ROWS;idx+=blockDim.x){int r=idx/N,c=idx-r*N;
   rhs[c*ROWS+r]=x[r*N+c];}
 if(tid==0){float total=0.f;for(int i=0;i<N;++i)total+=g[i*N+i];*mean=total/N;}
 __syncthreads();float shift=ridge*(*mean);
 #pragma unroll 1
 for(int panel=0;panel<N;panel+=PANEL){int end=panel+PANEL;
  if(tid==0){
   #pragma unroll
   for(int off=0;off<PANEL;++off){int col=panel+off;
    float d=factor[pidx(col,col)]+shift;
    #pragma unroll
    for(int k=panel;k<col;++k){float v=factor[pidx(col,k)];d=fmaf(-v,v,d);}
    factor[pidx(col,col)]=sqrtf(fmaxf(d,1.e-30f));
    for(int row=col+1;row<end;++row){float v=factor[pidx(row,col)];
     #pragma unroll
     for(int k=panel;k<col;++k)v=fmaf(-factor[pidx(row,k)],factor[pidx(col,k)],v);
     factor[pidx(row,col)]=v/factor[pidx(col,col)];}
   }
  }
  __syncthreads();
  for(int row=end+tid;row<N;row+=blockDim.x){
   #pragma unroll
   for(int off=0;off<PANEL;++off){int col=panel+off;float v=factor[pidx(row,col)];
    #pragma unroll
    for(int k=panel;k<col;++k)v=fmaf(-factor[pidx(row,k)],factor[pidx(col,k)],v);
    factor[pidx(row,col)]=v/factor[pidx(col,col)];}
  }
  __syncthreads();
  for(int idx=tid;idx<N*N;idx+=blockDim.x){int r=idx/N,c=idx-r*N;
   if(r>=end&&c>=end&&r>=c){float v=factor[pidx(r,c)];
    #pragma unroll
    for(int k=panel;k<end;++k)v=fmaf(-factor[pidx(r,k)],factor[pidx(c,k)],v);
    factor[pidx(r,c)]=v;}}
  __syncthreads();
 }
 #pragma unroll 1
 for(int panel=0;panel<N;panel+=PANEL){int end=panel+PANEL;
  if(tid<ROWS){int row=tid;
   #pragma unroll
   for(int off=0;off<PANEL;++off){int col=panel+off;float v=rhs[col*ROWS+row];
    #pragma unroll
    for(int k=panel;k<col;++k)v=fmaf(-factor[pidx(col,k)],rhs[k*ROWS+row],v);
    rhs[col*ROWS+row]=v/factor[pidx(col,col)];}
  }
  __syncthreads();int remaining=(N-end)*ROWS;
  for(int idx=tid;idx<remaining;idx+=blockDim.x){int col=end+idx/ROWS,row=idx%ROWS;
   float v=rhs[col*ROWS+row];
   #pragma unroll
   for(int k=panel;k<end;++k)v=fmaf(-factor[pidx(col,k)],rhs[k*ROWS+row],v);
   rhs[col*ROWS+row]=v;}
  __syncthreads();
 }
 for(int idx=tid;idx<N*ROWS;idx+=blockDim.x){int r=idx/N,c=idx-r*N;
   y[r*N+c]=rhs[c*ROWS+r];}
}
'''


@lru_cache(maxsize=1)
def kernel():
    return sub.CUDAKernel(sub._fast_nvrtc_compile(SOURCE, NAME), NAME)


@torch.no_grad()
def fused(matrix: torch.Tensor) -> torch.Tensor:
    gram = matrix.mT @ matrix
    output = torch.empty_like(matrix)
    kernel().launch(
        (matrix.shape[0], 1, 1),
        (256, 1, 1),
        (matrix, gram, output, matrix.shape[0], 1.0e-6),
        shared_mem=SHARED,
    )
    return output


@contextmanager
def patched():
    original = sub._lapack_child_cqr128
    sub._lapack_child_cqr128 = fused
    try:
        yield
    finally:
        sub._lapack_child_cqr128 = original


def timed(function, repeats=7, warmup=3):
    for _ in range(warmup):
        output = function()
    torch.cuda.synchronize()
    samples=[]
    for _ in range(repeats):
        clear_l2_cache();a=torch.cuda.Event(True);b=torch.cuda.Event(True)
        a.record();output=function();b.record();b.synchronize();samples.append(a.elapsed_time(b))
    return statistics.median(samples),samples,output


@torch.no_grad()
def main():
    matrix=generate_input(640,512,0,benchmark_input_seed(780001),"lapack_dense_even_spectrum")
    baseline=timed(lambda:sub.custom_kernel(matrix))
    with patched(): candidate=timed(lambda:sub.custom_kernel(matrix))
    print(f"baseline_ms={baseline[0]:.6f} samples={baseline[1]} correct={check_implementation(matrix,baseline[2])}",flush=True)
    print(f"candidate_ms={candidate[0]:.6f} samples={candidate[1]} correct={check_implementation(matrix,candidate[2])}",flush=True)


if __name__=="__main__":main()
