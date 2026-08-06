"""Double-buffered two-sided n32 Jacobi with two barriers per round."""

from __future__ import annotations

from functools import lru_cache

import torch

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed


NAME = "research_e226_n32_doublebuffer"
SOURCE = rf'''
#include <cuda_runtime.h>
extern "C" __global__ __launch_bounds__(512,1)
void {NAME}(const float*__restrict__ input,float*__restrict__ vectors,
 float*__restrict__ values,int batch){{
 constexpr int N=32,PITCH=33,NN=1024;
 int mid=blockIdx.x,tid=threadIdx.x,pair=tid>>5,lane=tid&31;
 if(mid>=batch)return;
 __shared__ float storage[4*N*PITCH];
 __shared__ float cosine[16],sine[16];
 __shared__ int permutation[N],converged;
 float*a0=storage,*a1=a0+N*PITCH,*q0=a1+N*PITCH,*q1=q0+N*PITCH;
 const float*src=input+(long long)mid*NN;
 for(int linear=tid;linear<NN;linear+=512){{
  int row=linear>>5,col=linear&31;
  a0[row*PITCH+col]=src[linear];
  q0[row*PITCH+col]=row==col?1.f:0.f;
 }}
 __syncthreads();
 float*ac=a0,*an=a1,*qc=q0,*qn=q1;
 #pragma unroll
 for(int sweep=0;sweep<8;++sweep){{
  #pragma unroll
  for(int round_id=0;round_id<31;++round_id){{
   if(tid<16){{
    int p=tid==0?round_id:(round_id+tid)%31;
    int r=tid==0?31:(round_id-tid+31)%31;
    float app=ac[p*PITCH+p],arr=ac[r*PITCH+r];
    float apr=.5f*(ac[p*PITCH+r]+ac[r*PITCH+p]);
    float tangent=0.f;
    if(fabsf(apr)>1.e-30f){{
     float tau=(arr-app)/(2.f*apr),sgn=tau>=0.f?1.f:-1.f;
     tangent=sgn/(fabsf(tau)+sqrtf(1.f+tau*tau));
    }}
    float c=rsqrtf(1.f+tangent*tangent);
    cosine[tid]=c;sine[tid]=tangent*c;
   }}
   __syncthreads();

   int cp=pair==0?round_id:(round_id+pair)%31;
   int cr=pair==0?31:(round_id-pair+31)%31;
   float cc=cosine[pair],cs=sine[pair];
   int row=lane;
   int row_pair,row_p,row_r;
   bool row_is_p;
   if(row==31){{row_pair=0;row_p=round_id;row_r=31;row_is_p=false;}}
   else{{
    int diff=row-round_id;if(diff<0)diff+=31;
    if(diff==0){{row_pair=0;row_p=round_id;row_r=31;row_is_p=true;}}
    else if(diff<=15){{
     row_pair=diff;row_p=row;row_r=(round_id-diff+31)%31;row_is_p=true;
    }}else{{
     row_pair=31-diff;row_p=(round_id+row_pair)%31;row_r=row;row_is_p=false;
    }}
   }}
   float rc=cosine[row_pair],rs=sine[row_pair];
   float xpp=ac[row_p*PITCH+cp],xpr=ac[row_p*PITCH+cr];
   float xrp=ac[row_r*PITCH+cp],xrr=ac[row_r*PITCH+cr];
   float yp=cc*xpp-cs*xpr,yr=cs*xpp+cc*xpr;
   float zp=cc*xrp-cs*xrr,zr=cs*xrp+cc*xrr;
   if(row_is_p){{
    an[row*PITCH+cp]=rc*yp-rs*zp;
    an[row*PITCH+cr]=rc*yr-rs*zr;
   }}else{{
    an[row*PITCH+cp]=rs*yp+rc*zp;
    an[row*PITCH+cr]=rs*yr+rc*zr;
   }}
   float qp=qc[row*PITCH+cp],qr=qc[row*PITCH+cr];
   qn[row*PITCH+cp]=cc*qp-cs*qr;
   qn[row*PITCH+cr]=cs*qp+cc*qr;
   __syncthreads();
   float*tmp=ac;ac=an;an=tmp;tmp=qc;qc=qn;qn=tmp;
  }}
  if(sweep>=4){{
   if(pair==0){{
    float block_off=0.f,block_scale=0.f;
    #pragma unroll
    for(int linear=lane;linear<NN;linear+=32){{
     int row=linear>>5,col=linear&31;float mag=fabsf(ac[row*PITCH+col]);
     block_scale=fmaxf(block_scale,mag);
     if(row!=col)block_off=fmaxf(block_off,mag);
    }}
    #pragma unroll
    for(int delta=16;delta;delta>>=1){{
     block_off=fmaxf(block_off,__shfl_down_sync(0xffffffff,block_off,delta));
     block_scale=fmaxf(block_scale,__shfl_down_sync(0xffffffff,block_scale,delta));
    }}
    if(lane==0)converged=block_off<=1.e-4f*block_scale;
   }}
   __syncthreads();
   if(converged)break;
  }}
 }}
 if(tid<N){{
  float key=ac[tid*PITCH+tid];int key_index=tid;
  #pragma unroll
  for(int width=2;width<=N;width<<=1){{
   #pragma unroll
   for(int stride=width>>1;stride;stride>>=1){{
    float other=__shfl_xor_sync(0xffffffff,key,stride);
    int other_index=__shfl_xor_sync(0xffffffff,key_index,stride);
    bool ascending=(tid&width)==0,lower=(tid&stride)==0;
    bool want_min=ascending==lower;
    bool take=want_min?other<key:other>key;
    if(take){{key=other;key_index=other_index;}}
   }}
  }}
  permutation[tid]=key_index;values[mid*N+tid]=key;
 }}
 __syncthreads();
 float*out=vectors+(long long)mid*NN;
 for(int linear=tid;linear<NN;linear+=512){{
  int row=linear>>5,col=linear&31;
  out[linear]=qc[row*PITCH+permutation[col]];
 }}
}}
'''


@lru_cache(maxsize=1)
def kernel():
    return sub.CUDAKernel(sub._fast_nvrtc_compile(SOURCE, NAME), NAME)


@torch.no_grad()
def solve(data: torch.Tensor):
    vectors = torch.empty_like(data)
    values = torch.empty(data.shape[:-1], device=data.device)
    kernel().launch(
        (data.shape[0], 1, 1),
        (512, 1, 1),
        (data, vectors, values, data.shape[0]),
    )
    return vectors, values


@torch.no_grad()
def main():
    data = generate_input(
        20, 32, 1, benchmark_input_seed(43214), "dense"
    )
    output = solve(data)
    torch.cuda.synchronize()
    print(check_implementation(data, output))
    samples = []
    for _ in range(50):
        begin = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        begin.record(); output = solve(data); end.record(); end.synchronize()
        samples.append(begin.elapsed_time(end))
    print(sum(samples) / len(samples), min(samples), max(samples))


if __name__ == "__main__":
    main()
