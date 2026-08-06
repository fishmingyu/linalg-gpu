"""DSM cluster-4 prototype for the n176 block-Householder reduction."""

from __future__ import annotations

from functools import lru_cache

import torch

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed


NAME = "research_e224_reduce176_block4_cluster4"
TRI = 176 * 177 // 2
SHARED_BYTES = (TRI + 2 * 4 * 176 + 176 + 32 + 2 * 4 * 4) * 4


SOURCE = rf'''
#include <cuda_runtime.h>
#include <cooperative_groups.h>
namespace cg = cooperative_groups;
constexpr int N=176,TRI=N*(N+1)/2,B=4,CLUSTER=4,WARPS=8;
extern "C" __global__ __cluster_dims__(4,1,1) __launch_bounds__(256,1)
void {NAME}(const float*__restrict__ input,
 float*__restrict__ saved,float*__restrict__ dout,float*__restrict__ eout,
 unsigned long long*__restrict__ timers){{
 cg::cluster_group cluster=cg::this_cluster();
 int rank=cluster.block_rank(),mid=blockIdx.x>>2,tid=threadIdx.x;
 int lane=tid&31,warp=tid>>5,gtid=rank*blockDim.x+tid;
 constexpr int TOTAL=CLUSTER*256;
 extern __shared__ float local[];
 float*local_a=local,*local_V=local_a+TRI,*local_W=local_V+B*N;
 float*local_x=local_W+B*N,*local_scratch=local_x+N;
 float*local_ca=local_scratch+32,*local_cb=local_ca+CLUSTER*B;
 float*a=cluster.map_shared_rank(local_a,0);
 float*V=cluster.map_shared_rank(local_V,0);
 float*W=cluster.map_shared_rank(local_W,0);
 float*xvec=cluster.map_shared_rank(local_x,0);
 float*scratch=cluster.map_shared_rank(local_scratch,0);
 float*coeff_a=cluster.map_shared_rank(local_ca,0);
 float*coeff_b=cluster.map_shared_rank(local_cb,0);
 const float*src=input+(long long)mid*N*N;
 float*sv=saved+(long long)mid*N*N;
 for(int row=rank;row<N;row+=CLUSTER)if(tid<=row)
   a[row*(row+1)/2+tid]=src[row*N+tid];
 cluster.sync();
 if(rank==0&&tid==0)timers[mid*5]=clock64();
 for(int panel=0;panel<N-2;panel+=B){{
  int count=min(B,N-2-panel);
  #pragma unroll
  for(int p=0;p<B;++p){{
   if(p>=count)break;
   int col=panel+p,begin=col+1,length=N-begin;
   float local_sum=0.f;
   for(int i=gtid;i<length;i+=TOTAL){{
    int row=begin+i;
    float value=a[row*(row+1)/2+col];
    #pragma unroll
    for(int h=0;h<B;++h)if(h<p)
      value-=V[h*N+row]*W[h*N+col]+W[h*N+row]*V[h*N+col];
    xvec[i]=value; local_sum=fmaf(value,value,local_sum);
   }}
   #pragma unroll
   for(int sh=16;sh;sh>>=1)
     local_sum+=__shfl_down_sync(0xffffffff,local_sum,sh);
   if(lane==0)scratch[rank*WARPS+warp]=local_sum;
   cluster.sync();
   if(rank==0&&tid<32){{
    float total=scratch[tid];
    #pragma unroll
    for(int sh=16;sh;sh>>=1)
      total+=__shfl_down_sync(0xffffffff,total,sh);
    if(tid==0)scratch[0]=total;
   }}
   cluster.sync();
   float norm=sqrtf(scratch[0]),first=xvec[0];
   float beta=-copysignf(norm,first);
   float rn=sqrtf(fmaxf(2.f*norm*(norm+fabsf(first)),0.f));
   float inv=rn>0.f?1.f/rn:0.f;
   if(rank==0&&tid==0){{
    eout[mid*N+col]=beta;
    float dv=a[col*(col+1)/2+col];
    #pragma unroll
    for(int h=0;h<B;++h)if(h<p)
      dv-=2.f*V[h*N+col]*W[h*N+col];
    dout[mid*N+col]=dv;
   }}
   for(int i=gtid;i<length;i+=TOTAL){{
    float value=xvec[i]; if(i==0)value-=beta; value*=inv;
    V[p*N+begin+i]=value; sv[col*N+begin+i]=value;
   }}
   cluster.sync();
   if(warp<p){{
    float da=0.f,db=0.f;
    for(int i=rank*32+lane;i<length;i+=CLUSTER*32){{
     int row=begin+i;
     da=fmaf(W[warp*N+row],V[p*N+row],da);
     db=fmaf(V[warp*N+row],V[p*N+row],db);
    }}
    #pragma unroll
    for(int sh=16;sh;sh>>=1){{
     da+=__shfl_down_sync(0xffffffff,da,sh);
     db+=__shfl_down_sync(0xffffffff,db,sh);
    }}
    if(lane==0){{coeff_a[rank*B+warp]=da;coeff_b[rank*B+warp]=db;}}
   }}
   cluster.sync();
   if(rank==0&&tid<p){{
    float da=0.f,db=0.f;
    #pragma unroll
    for(int r=0;r<CLUSTER;++r){{da+=coeff_a[r*B+tid];db+=coeff_b[r*B+tid];}}
    coeff_a[tid]=da;coeff_b[tid]=db;
   }}
   cluster.sync();
   constexpr int G=4;
   int mlane=gtid&(G-1),row=gtid/G;
   float product=0.f;
   if(row<length){{
    int gr=begin+row;
    for(int j=mlane;j<length;j+=G){{
     int gc=begin+j,rr=gr>=gc?gr:gc,cc=gr>=gc?gc:gr;
     product=fmaf(a[rr*(rr+1)/2+cc],V[p*N+gc],product);
    }}
   }}
   #pragma unroll
   for(int sh=G/2;sh;sh>>=1)
     product+=__shfl_down_sync(0xffffffff,product,sh);
   float lp=0.f;
   if(mlane==0&&row<length){{
    int gr=begin+row;
    #pragma unroll
    for(int h=0;h<B;++h)if(h<p)
      product-=V[h*N+gr]*coeff_a[h]+W[h*N+gr]*coeff_b[h];
    W[p*N+gr]=product; lp=V[p*N+gr]*product;
   }}
   #pragma unroll
   for(int sh=16;sh;sh>>=1)
     lp+=__shfl_down_sync(0xffffffff,lp,sh);
   if(lane==0)scratch[rank*WARPS+warp]=lp;
   cluster.sync();
   if(rank==0&&tid<32){{
    float total=scratch[tid];
    #pragma unroll
    for(int sh=16;sh;sh>>=1)
      total+=__shfl_down_sync(0xffffffff,total,sh);
    if(tid==0)scratch[0]=total;
   }}
   cluster.sync();
   float projection=scratch[0];
   for(int i=gtid;i<length;i+=TOTAL){{
    int gr=begin+i;
    W[p*N+gr]=2.f*(W[p*N+gr]-projection*V[p*N+gr]);
   }}
   cluster.sync();
  }}
  int begin=panel+count,length=N-begin;
  constexpr int PAIRS=16,ROWS=64;
  int tr=gtid/PAIRS,tp=gtid-tr*PAIRS;
  for(int rb=0;rb<length;rb+=ROWS)
   for(int cb=0;cb<rb+ROWS;cb+=2*PAIRS){{
    int i=rb+tr,j=cb+2*tp;
    if(i<length&&j<length&&j<=i){{
     int gr=begin+i,gc=begin+j;
     float value=a[gr*(gr+1)/2+gc];
     #pragma unroll
     for(int h=0;h<B;++h)if(h<count)
       value-=V[h*N+gr]*W[h*N+gc]+W[h*N+gr]*V[h*N+gc];
     a[gr*(gr+1)/2+gc]=value;
     if(j+1<length&&j+1<=i){{
      ++gc; value=a[gr*(gr+1)/2+gc];
      #pragma unroll
      for(int h=0;h<B;++h)if(h<count)
        value-=V[h*N+gr]*W[h*N+gc]+W[h*N+gr]*V[h*N+gc];
      a[gr*(gr+1)/2+gc]=value;
     }}
    }}
   }}
  cluster.sync();
 }}
 if(rank==0&&tid==0){{
  eout[mid*N+N-2]=a[(N-1)*N/2+N-2]; eout[mid*N+N-1]=0.f;
  dout[mid*N+N-2]=a[(N-2)*(N-1)/2+N-2];
  dout[mid*N+N-1]=a[(N-1)*N/2+N-1]; timers[mid*5+1]=clock64();
 }}
}}
'''


@lru_cache(maxsize=1)
def kernel():
    return sub.CUDAKernel(sub._fast_nvrtc_compile(SOURCE, NAME), NAME)


OWNER_NAME = "research_e224_reduce176_owner_cluster4"


def _owner_cluster4_source() -> str:
    source = sub._E185_N176_BLOCK4_REDUCE_SOURCE
    replacements = (
        (
            "#include <cuda_runtime.h>\n",
            "#include <cuda_runtime.h>\n#include <cooperative_groups.h>\n"
            "namespace cg = cooperative_groups;\n",
        ),
        (
            "extern \"C\" __global__ __launch_bounds__(768,1)\n"
            "void e185_reduce176_block4(",
            "extern \"C\" __global__ __cluster_dims__(4,1,1) "
            "__launch_bounds__(768,1)\n"
            f"void {OWNER_NAME}(",
        ),
        (
            " int mid=blockIdx.x,tid=threadIdx.x,warp=tid>>5,lane=tid&31;",
            " cg::cluster_group cluster=cg::this_cluster();\n"
            " int rank=cluster.block_rank(),mid=blockIdx.x>>2;\n"
            " int tid=threadIdx.x,warp=tid>>5,lane=tid&31;\n"
            " int gtid=rank*blockDim.x+tid;",
        ),
        (
            " float*a=sm,*V=a+TRI,*W=V+B*N,*xvec=W+B*N,*scratch=xvec+N;\n"
            " float*coeff_a=scratch+32,*coeff_b=coeff_a+B;",
            " float*local_a=sm,*local_V=local_a+TRI,*local_W=local_V+B*N;\n"
            " float*local_xvec=local_W+B*N,*local_scratch=local_xvec+N;\n"
            " float*local_coeff_a=local_scratch+32,*local_coeff_b=local_coeff_a+B;\n"
            " float*a=cluster.map_shared_rank(local_a,0);\n"
            " float*V=cluster.map_shared_rank(local_V,0);\n"
            " float*W=cluster.map_shared_rank(local_W,0);\n"
            " float*xvec=cluster.map_shared_rank(local_xvec,0);\n"
            " float*scratch=cluster.map_shared_rank(local_scratch,0);\n"
            " float*coeff_a=cluster.map_shared_rank(local_coeff_a,0);\n"
            " float*coeff_b=cluster.map_shared_rank(local_coeff_b,0);",
        ),
        (
            " for(int row=0;row<N;++row)if(tid<=row)\n"
            "   a[row*(row+1)/2+tid]=src[row*N+tid];\n"
            " __syncthreads();\n"
            " if(tid==0)timers[mid*5]=clock64();",
            " if(rank==0){\n"
            "  for(int row=0;row<N;++row)if(tid<=row)\n"
            "    a[row*(row+1)/2+tid]=src[row*N+tid];\n"
            "  __syncthreads();\n"
            " }\n"
            " cluster.sync();\n"
            " if(rank==0&&tid==0)timers[mid*5]=clock64();",
        ),
        (
            "  #pragma unroll\n  for(int p=0;p<B;++p){",
            "  if(rank==0){\n  #pragma unroll\n  for(int p=0;p<B;++p){",
        ),
        (
            "  int begin=panel+count,length=N-begin;\n"
            "  constexpr int PAIRS=16,ROWS=48;\n"
            "  int tr=tid/PAIRS,tp=tid-tr*PAIRS;",
            "  }\n"
            "  cluster.sync();\n"
            "  int begin=panel+count,length=N-begin;\n"
            "  constexpr int PAIRS=16,ROWS=192;\n"
            "  int tr=gtid/PAIRS,tp=gtid-tr*PAIRS;",
        ),
        (
            "  __syncthreads();\n }\n if(tid==0){",
            "  cluster.sync();\n }\n if(rank==0&&tid==0){",
        ),
    )
    for old, new in replacements:
        if source.count(old) != 1:
            raise RuntimeError(f"owner-cluster template mismatch: {old[:48]!r}")
        source = source.replace(old, new, 1)
    return source


@lru_cache(maxsize=1)
def owner_kernel():
    source = _owner_cluster4_source()
    return sub.CUDAKernel(
        sub._fast_nvrtc_compile(source, OWNER_NAME), OWNER_NAME
    )


@torch.no_grad()
def solve(data: torch.Tensor):
    batch = data.shape[0]
    vectors = torch.empty_like(data)
    values = torch.empty((batch, 176), device=data.device)
    reflectors = torch.empty_like(data)
    diagonal = torch.empty_like(values)
    off_diagonal = torch.empty_like(values)
    timers = torch.empty((batch, 5), device=data.device, dtype=torch.int64)
    kernel().launch(
        (batch * 4, 1, 1),
        (256, 1, 1),
        (data, reflectors, diagonal, off_diagonal, timers),
        shared_mem=SHARED_BYTES,
    )
    sub._e148_solve176_kernel(23, parallel_mgs=True).launch(
        (batch * 2, 1, 1),
        (256, 1, 1),
        (reflectors, diagonal, off_diagonal, vectors, values, timers),
        shared_mem=sub._E148_SOLVE176_SHARED_BYTES,
    )
    return sub._tensor_wy_backtransform_saved_(vectors, reflectors), values


@torch.no_grad()
def solve_owner(data: torch.Tensor):
    batch = data.shape[0]
    vectors = torch.empty_like(data)
    values = torch.empty((batch, 176), device=data.device)
    reflectors = torch.empty_like(data)
    diagonal = torch.empty_like(values)
    off_diagonal = torch.empty_like(values)
    timers = torch.empty((batch, 5), device=data.device, dtype=torch.int64)
    owner_kernel().launch(
        (batch * 4, 1, 1),
        (768, 1, 1),
        (data, reflectors, diagonal, off_diagonal, timers),
        shared_mem=sub._E185_N176_BLOCK4_SHARED_BYTES,
    )
    sub._e148_solve176_kernel(23, parallel_mgs=True).launch(
        (batch * 2, 1, 1),
        (256, 1, 1),
        (reflectors, diagonal, off_diagonal, vectors, values, timers),
        shared_mem=sub._E148_SOLVE176_SHARED_BYTES,
    )
    return sub._tensor_wy_backtransform_saved_(vectors, reflectors), values


@torch.no_grad()
def main():
    data = generate_input(
        40, 176, 1, benchmark_input_seed(423011), "dense"
    )
    output = solve(data)
    torch.cuda.synchronize()
    print(check_implementation(data, output))
    samples = []
    for _ in range(10):
        begin = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        begin.record()
        output = solve(data)
        end.record()
        end.synchronize()
        samples.append(begin.elapsed_time(end))
    print(samples, sum(samples) / len(samples))

    output = solve_owner(data)
    torch.cuda.synchronize()
    print("owner", check_implementation(data, output))
    samples = []
    for _ in range(10):
        begin = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        begin.record()
        output = solve_owner(data)
        end.record()
        end.synchronize()
        samples.append(begin.elapsed_time(end))
    print("owner", samples, sum(samples) / len(samples))


if __name__ == "__main__":
    main()
